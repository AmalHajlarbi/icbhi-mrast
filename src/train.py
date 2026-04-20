"""
train.py — Boucle d'entraînement complète MR-AST
  - ASAM optimizer (Adaptive Sharpness-Aware Minimization)
  - Gradient accumulation (effective batch = 32)
  - Automatic Mixed Precision (AMP) pour T4
  - Curriculum learning (easy → hard)
  - Early stopping sur macro recall (patience=12)
  - Log SoftRecall loss à chaque step et epoch
  - Sauvegarde best model (recall + icbhi)
  - Checkpoint périodique tous les 5 epochs
"""

import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
try:
    from torch.amp import GradScaler, autocast
    _AMP_DEVICE = "cuda"
except ImportError:
    from torch.cuda.amp import GradScaler, autocast
    _AMP_DEVICE = None
from torch.utils.data import DataLoader

from config import Config
from dataset import get_dataloaders, ICBHIDataset, oversample_minority
from model import MRAST
from loss import MRASTLoss
from eval import evaluate, optimize_thresholds, print_metrics
from utils import set_seed, get_logger, save_checkpoint, gpu_mem_report, save_json


# ─── ASAM Optimizer ───────────────────────────────────────────────────────────

class ASAM:
    """
    Adaptive Sharpness-Aware Minimization (Kwon et al., ICML 2021).
    Améliore SAM en normalisant la perturbation par les paramètres eux-mêmes.
    Invariant à l'échelle → plus robuste sur des surfaces de perte irrégulières.
    """

    def __init__(self, optimizer: torch.optim.Optimizer,
                 model: nn.Module,
                 rho: float = Config.RHO_ASAM,
                 eta: float = Config.ETA_ASAM):
        self.optimizer = optimizer
        self.model     = model
        self.rho       = rho
        self.eta       = eta
        self._e_w_buf: Dict = {}

    @torch.no_grad()
    def ascent_step(self) -> None:
        wgrads = []
        for name, p in self.model.named_parameters():
            if p.grad is None:
                continue
            t_w = torch.abs(p) + self.eta
            wgrads.append(torch.norm(t_w * p.grad, p=2))

        wgrad_norm = torch.stack(wgrads).norm(p=2) + 1e-16

        for name, p in self.model.named_parameters():
            if p.grad is None:
                continue
            t_w  = torch.abs(p) + self.eta
            e_w  = (t_w ** 2) * p.grad * self.rho / wgrad_norm
            p.add_(e_w)
            self._e_w_buf[name] = e_w

    @torch.no_grad()
    def descent_step(self) -> None:
        for name, p in self.model.named_parameters():
            if name in self._e_w_buf:
                p.sub_(self._e_w_buf[name])
        self._e_w_buf.clear()
        self.optimizer.step()
        self.optimizer.zero_grad()

    def zero_grad(self) -> None:
        self.optimizer.zero_grad()

    @property
    def param_groups(self):
        return self.optimizer.param_groups


# ─── Étape d'entraînement ─────────────────────────────────────────────────────

def train_step(
    model:      nn.Module,
    batch:      Tuple[Dict[str, torch.Tensor], torch.Tensor],
    criterion:  MRASTLoss,
    optimizer:  ASAM,
    scaler:     GradScaler,
    device:     torch.device,
    grad_accum: int = Config.GRAD_ACCUM,
    step_idx:   int = 0,
) -> Dict[str, float]:
    """
    Double forward pass ASAM avec AMP.
    Retourne le breakdown de la loss (inclut soft_recall si RecallBoostLoss).
    """
    feats, labels = batch
    mel   = feats["mel"].to(device)
    mfcc  = feats["mfcc"].to(device)
    cqt   = feats["cqt"].to(device)
    y     = labels.to(device)

    # ── ASAM Step 1 : forward + backward pour calculer le gradient ────────
    _ctx = autocast(_AMP_DEVICE, enabled=Config.USE_AMP) if _AMP_DEVICE else autocast(enabled=Config.USE_AMP)
    with _ctx:
        logits, proto_sim = model(mel, mfcc, cqt)
        loss, breakdown   = criterion(logits, proto_sim, y)
        loss = loss / grad_accum

    scaler.scale(loss).backward()

    if (step_idx + 1) % grad_accum == 0:
        # Unscale UNE SEULE FOIS avant clip + ascent
        scaler.unscale_(optimizer.optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        # Ascent step ASAM : perturbe les poids
        optimizer.ascent_step()

        # ── ASAM Step 2 : forward au voisin perturbé ──────────────────────
        # Important : on repart d'un scaler propre pour le 2e backward
        # → on n'appelle PAS scaler.unscale_() une 2e fois
        _ctx2 = autocast(_AMP_DEVICE, enabled=Config.USE_AMP) if _AMP_DEVICE else autocast(enabled=Config.USE_AMP)
        with _ctx2:
            logits2, proto_sim2 = model(mel, mfcc, cqt)
            loss2, _            = criterion(logits2, proto_sim2, y)
            loss2 = loss2 / grad_accum

        # backward du step 2 sans scaler (gradients non scalés car poids perturbés)
        loss2.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        # Descent step : annule la perturbation + mise à jour réelle
        optimizer.descent_step()

        # Update scaler après le cycle complet
        scaler.update()

    return {k: v * grad_accum for k, v in breakdown.items()}


# ─── Epoch d'entraînement ─────────────────────────────────────────────────────

def train_epoch(
    model:     nn.Module,
    loader:    DataLoader,
    criterion: MRASTLoss,
    optimizer: ASAM,
    scaler:    GradScaler,
    device:    torch.device,
    epoch:     int,
    epochs:    int,
    logger,
) -> Dict[str, float]:
    from tqdm import tqdm
    model.train()

    running_loss: Dict[str, float] = {
        "total": 0.0, "asl": 0.0, "cbfl": 0.0, "proto": 0.0, "soft_recall": 0.0
    }
    all_preds:  List[int] = []
    all_labels: List[int] = []
    n_steps = len(loader)

    # Barre tqdm — visible pendant l'epoch, disparaît après (leave=False)
    pbar = tqdm(
        loader,
        desc=f"Epoch {epoch}/{epochs}",
        leave=False,
        dynamic_ncols=True,
    )

    for step_idx, (feats, labels) in enumerate(pbar):
        breakdown = train_step(
            model, (feats, labels), criterion, optimizer,
            scaler, device, Config.GRAD_ACCUM, step_idx,
        )
        for k in running_loss:
            running_loss[k] += breakdown.get(k, 0.0)

        with torch.no_grad():
            mel  = feats["mel"].to(device)
            mfcc = feats["mfcc"].to(device)
            cqt  = feats["cqt"].to(device)
            _ctx_inf = (autocast(_AMP_DEVICE, enabled=Config.USE_AMP)
                        if _AMP_DEVICE else autocast(enabled=Config.USE_AMP))
            with _ctx_inf:
                logits, _ = model(mel, mfcc, cqt)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

        # Mise à jour postfix tqdm avec la loss courante
        avg_loss_so_far = running_loss["total"] / (step_idx + 1)
        pbar.set_postfix({"Loss": f"{avg_loss_so_far:.3f}"})

    pbar.close()

    from sklearn.metrics import recall_score
    tr_recall = recall_score(all_labels, all_preds,
                             average="macro", zero_division=0)
    avg_loss  = {k: v / n_steps for k, v in running_loss.items()}
    avg_loss["macro_recall"] = tr_recall
    return avg_loss


# ─── Warmup LR ────────────────────────────────────────────────────────────────

def set_lr(optimizer: ASAM, lr: float) -> None:
    for g in optimizer.param_groups:
        g["lr"] = lr


# ─── Pipeline d'entraînement complet ──────────────────────────────────────────

def train(
    data_dir:   str            = Config.DATA_DIR,
    split_file: str            = Config.SPLIT_FILE,
    output_dir: str            = Config.OUTPUT_DIR,
    epochs:     int            = Config.EPOCHS,
    resume:     Optional[str]  = None,
) -> None:
    set_seed(Config.SEED)
    Config.make_dirs()
    logger = get_logger("mrast", os.path.join(output_dir, "train.log"))
    device = torch.device(Config.DEVICE)
    logger.info(f"Device: {device}  |  AMP: {Config.USE_AMP}")

    # ── DataLoaders ───────────────────────────────────────────────────────
    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir=data_dir,
        split_file=split_file,
        cache_dir=Config.CACHE_DIR,
        batch_size=Config.BATCH_SIZE,
        num_workers=Config.NUM_WORKERS,
    )

    # ── Modèle ────────────────────────────────────────────────────────────
    model  = MRAST(pretrained=True).to(device)
    params = model.count_params()
    logger.info(f"Model: {params['total']/1e6:.1f}M total  "
                f"({params['trainable']/1e6:.1f}M trainable)")

    # ── Loss ──────────────────────────────────────────────────────────────
    # MRASTLoss = RecallBoostLoss (alias dans loss.py)
    # Contient : ASL + CBFL + PrototypeLoss + SoftRecallLoss
    criterion = MRASTLoss()

    # ── Optimizer ─────────────────────────────────────────────────────────
    param_groups = model.get_param_groups(Config.LR_BASE, Config.LR_BACKBONE)
    base_opt = torch.optim.AdamW(param_groups, weight_decay=Config.WEIGHT_DECAY)
    optimizer = ASAM(base_opt, model, rho=Config.RHO_ASAM, eta=Config.ETA_ASAM)

    # ── Scheduler cosine ──────────────────────────────────────────────────
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        base_opt,
        T_max=max(1, epochs - Config.WARMUP_EPOCHS),
        eta_min=1e-7,
    )
    scaler = GradScaler(_AMP_DEVICE, enabled=Config.USE_AMP) if _AMP_DEVICE else GradScaler(enabled=Config.USE_AMP)

    start_epoch = 1
    best_recall = 0.0
    best_icbhi  = 0.0
    thresholds  = [0.5] * Config.N_CLASSES
    history:    List[dict] = []

    # ── Resume depuis checkpoint ──────────────────────────────────────────
    if resume and os.path.exists(resume):
        ckpt = torch.load(resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        start_epoch = ckpt.get("epoch", 1) + 1
        best_recall = ckpt.get("best_recall", 0.0)
        if "optimizer_state" in ckpt:
            base_opt.load_state_dict(ckpt["optimizer_state"])
        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        logger.info(f"Resumed from {resume} (epoch {start_epoch - 1}, "
                    f"best_recall={best_recall:.4f})")

    # ── Early stopping ────────────────────────────────────────────────────
    PATIENCE       = 8
    no_improve_cnt = 0

    # ── Boucle d'entraînement ─────────────────────────────────────────────
    print("\n🚀Train begins")
    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()

        # ── Warmup LR linéaire ────────────────────────────────────────────
        if epoch <= Config.WARMUP_EPOCHS:
            lr = Config.LR_WARMUP + (Config.LR_BASE - Config.LR_WARMUP) * \
                 epoch / Config.WARMUP_EPOCHS
            set_lr(optimizer, lr)
        else:
            scheduler.step()

        # ── Curriculum learning ───────────────────────────────────────────
        if epoch == Config.CURRICULUM_HARD_EPOCH:
            logger.info("[Curriculum] Switching to hard examples (full dataset)")

        # ── Train epoch ───────────────────────────────────────────────────
        train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, scaler, device, epoch, epochs, logger
        )

        # ── Validation ────────────────────────────────────────────────────
        val_metrics = evaluate(model, val_loader, device, thresholds=thresholds)

        elapsed = time.time() - t0

        # ── Affichage style article ───────────────────────────────────────
        se    = val_metrics["macro_recall"]
        sp    = val_metrics["specificity"]
        score = val_metrics["icbhi_score"]
        avg_loss_val = train_metrics["total"]
        print(
            f"Epoch {epoch}: "
            f"Avg Loss={avg_loss_val:.4f} | "
            f"Score={score:.4f} "
            f"(Se={se:.2f}, Sp={sp:.2f})"
        )
        # Log fichier complet (pour train.log)
        logger.info(
            f"Epoch {epoch:03d}/{epochs} | "
            f"Loss={avg_loss_val:.4f} | "
            f"Score={score:.4f} (Se={se:.2f}, Sp={sp:.2f}) | "
            f"SoftRecall={train_metrics.get('soft_recall', 0.0):.4f} | "
            f"LR={base_opt.param_groups[0]['lr']:.2e} | "
            f"t={elapsed:.0f}s"
        )

        # ── Sauvegarde best recall ────────────────────────────────────────
        if val_metrics["macro_recall"] > best_recall:
            best_recall    = val_metrics["macro_recall"]
            no_improve_cnt = 0
            save_checkpoint(
                {
                    "model_state": model.state_dict(),
                    "epoch":       epoch,
                    "best_recall": best_recall,
                    "val_metrics": val_metrics,
                },
                os.path.join(output_dir, "best_recall.pth"),
            )
            logger.info(f"  ✓ Best recall: {best_recall:.4f} — saved")
            print(f"    --> 💾 Last best Saved ({best_recall:.4f})")
        else:
            no_improve_cnt += 1
            logger.info(f"  → Pas d'amélioration recall ({no_improve_cnt}/{PATIENCE})")

        # ── Sauvegarde best ICBHI ─────────────────────────────────────────
        if val_metrics["icbhi_score"] > best_icbhi:
            best_icbhi = val_metrics["icbhi_score"]
            save_checkpoint(
                {
                    "model_state": model.state_dict(),
                    "epoch":       epoch,
                    "best_icbhi":  best_icbhi,
                },
                os.path.join(output_dir, "best_icbhi.pth"),
            )
            logger.info(f"  ✓ Best ICBHI: {best_icbhi:.4f} — saved")

        # ── Early stopping ────────────────────────────────────────────────
        if no_improve_cnt >= PATIENCE:
            print(f"\n⛔ Early stopping epoch {epoch} "
                  f"(patience={PATIENCE}, best={best_recall:.4f})")
            logger.info(f"Early stopping à l'epoch {epoch}")
            break

        # ── Historique ────────────────────────────────────────────────────
        record = {
            "epoch":          epoch,
            "train_loss":     train_metrics["total"],
            "train_recall":   train_metrics["macro_recall"],
            "soft_recall_loss": train_metrics.get("soft_recall", 0.0),
            "val_recall":     val_metrics["macro_recall"],
            "val_icbhi":      val_metrics["icbhi_score"],
            "val_f1":         val_metrics["macro_f1"],
        }
        history.append(record)
        save_json(history, os.path.join(output_dir, "history.json"))

        # ── Checkpoint périodique ─────────────────────────────────────────
        if epoch % 5 == 0:
            save_checkpoint(
                {
                    "model_state":     model.state_dict(),
                    "epoch":           epoch,
                    "best_recall":     best_recall,
                    "optimizer_state": base_opt.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                },
                os.path.join(output_dir, f"checkpoint_epoch_{epoch}.pth"),
            )
            logger.info(f"  💾 Checkpoint périodique sauvegardé (E{epoch})")

    # ── Post-training : optimisation des seuils ───────────────────────────
    logger.info("\n=== Post-training threshold optimisation ===")
    ckpt_path = os.path.join(output_dir, "best_recall.pth")
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        logger.info(f"Meilleur modèle rechargé (epoch {ckpt.get('epoch','?')})")

    thresholds = optimize_thresholds(model, val_loader, device)
    logger.info(f"Seuils optimisés : {dict(zip(Config.CLASSES, thresholds))}")
    save_json({"thresholds": thresholds},
              os.path.join(output_dir, "thresholds.json"))

    # ── Évaluation finale sur le test set ─────────────────────────────────
    logger.info("\n=== Final evaluation on TEST set ===")
    test_metrics = evaluate(model, test_loader, device, thresholds=thresholds)
    print_metrics(test_metrics)
    save_json(test_metrics, os.path.join(output_dir, "test_results.json"))

    logger.info("\nTraining complete.")
    logger.info(f"Best Val Recall : {best_recall:.4f}")
    logger.info(f"Best Val ICBHI  : {best_icbhi:.4f}")


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",   default=Config.DATA_DIR)
    parser.add_argument("--split_file", default=Config.SPLIT_FILE)
    parser.add_argument("--output_dir", default=Config.OUTPUT_DIR)
    parser.add_argument("--epochs",     type=int, default=Config.EPOCHS)
    parser.add_argument("--resume",     default=None)
    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        split_file=args.split_file,
        output_dir=args.output_dir,
        epochs=args.epochs,
        resume=args.resume,
    )
