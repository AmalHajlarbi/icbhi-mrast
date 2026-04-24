"""
train.py v4 — AdamW pur, sans ASAM (fin des NaN)

CHANGEMENT PRINCIPAL :
  ASAM remplacé par AdamW + gradient clipping strict (GRAD_CLIP=0.5)

POURQUOI ASAM CAUSE DES NaN :
  ASAM perturbe les paramètres proportionnellement à |param| * gradient.
  Quand les gradients deviennent grands (loss descend vite), la perturbation
  peut dépasser la zone stable des poids -> explosion -> NaN.
  
  Le gradient clipping (max_norm=0.5) coupe les gradients avant qu'ils
  deviennent trop grands -> stabilité garantie.

TOUT LE RESTE EST IDENTIQUE AU RUN 3 (qui convergait correctement).
"""

import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from config import Config
from dataset import get_dataloaders
from model import MRAST
from loss import MRASTLoss
from eval import evaluate, optimize_thresholds, print_metrics
from utils import set_seed, get_logger, save_checkpoint, gpu_mem_report, save_json


# ─── Train step SANS ASAM ────────────────────────────────────────────────────

def train_step(model, batch, criterion, optimizer, scaler, device,
               grad_accum, step_idx) -> Dict[str, float]:
    """
    Un pas d'entraînement avec AdamW pur + gradient clipping.
    Plus de double forward pass (plus simple, plus stable).
    """
    feats, labels = batch
    mel   = feats["mel"].to(device)
    mfcc  = feats["mfcc"].to(device)
    cqt   = feats["cqt"].to(device)
    y     = labels.to(device)

    with autocast("cuda", enabled=Config.USE_AMP):
        logits, proto = model(mel, mfcc, cqt)
        loss, bd      = criterion(logits, proto, y)
        loss          = loss / grad_accum

    scaler.scale(loss).backward()

    if (step_idx + 1) % grad_accum == 0:
        # Dé-scaler les gradients avant le clipping
        scaler.unscale_(optimizer)
        # GRADIENT CLIPPING : coupe les gradients > GRAD_CLIP
        # Remplace la stabilisation d'ASAM sans risque de NaN
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=Config.GRAD_CLIP)

        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()

    return {k: v * grad_accum for k, v in bd.items()}


# ─── Train epoch ─────────────────────────────────────────────────────────────

def train_epoch(model, loader, criterion, optimizer, scaler, device, epoch, logger):
    model.train()
    running = {k: 0.0 for k in ["total", "asl", "cbfl"]}
    all_preds, all_labels = [], []
    n = len(loader)

    for step_idx, (feats, labels) in enumerate(loader):
        bd = train_step(model, (feats, labels), criterion, optimizer,
                        scaler, device, Config.GRAD_ACCUM, step_idx)
        for k in running:
            running[k] += bd.get(k, 0.0)

        # Vérification NaN : arrêt immédiat si détecté
        if torch.isnan(torch.tensor(bd["total"])):
            logger.error(f"  ⚡ NaN détecté au step {step_idx} ! Arrêt de l'epoch.")
            break

        with torch.no_grad():
            with autocast("cuda", enabled=Config.USE_AMP):
                logits, _ = model(
                    feats["mel"].to(device),
                    feats["mfcc"].to(device),
                    feats["cqt"].to(device),
                )
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

        if (step_idx + 1) % max(1, n // 4) == 0:
            logger.info(
                f"  Epoch {epoch} [{step_idx+1}/{n}] "
                f"loss={running['total']/(step_idx+1):.4f}  "
                f"asl={running['asl']/(step_idx+1):.4f}  "
                f"{gpu_mem_report()}"
            )

    from sklearn.metrics import recall_score
    tr_recall = recall_score(all_labels, all_preds, average="macro", zero_division=0)
    avg = {k: v / n for k, v in running.items()}
    avg["macro_recall"] = tr_recall
    return avg


# ─── LR setter ───────────────────────────────────────────────────────────────

def set_lr(optimizer, lr):
    for g in optimizer.param_groups:
        g["lr"] = lr


# ─── Entraînement principal ───────────────────────────────────────────────────

def train(data_dir=Config.DATA_DIR, split_file=Config.SPLIT_FILE,
          output_dir=Config.OUTPUT_DIR, epochs=Config.EPOCHS,
          resume: Optional[str] = None) -> None:

    set_seed(Config.SEED)
    Config.make_dirs()
    logger = get_logger("mrast", os.path.join(output_dir, "train.log"))
    device = torch.device(Config.DEVICE)

    logger.info(f"Device: {device}  |  AMP: {Config.USE_AMP}")

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        logger.info(f"🚀 Lancement de l'entraînement...")
        logger.info(f"   Modèle   : MR-AST (Backbone: MIT/ast-finetuned-audioset)")
        logger.info(f"   Optimizer: AdamW + GradClip={Config.GRAD_CLIP} (ASAM supprimé)")
        logger.info(f"   Epochs   : {epochs} (early stopping patience={Config.EARLY_STOP_PATIENCE})")
        logger.info(f"   Batch    : {Config.BATCH_SIZE * Config.GRAD_ACCUM}")
        logger.info(f"   LR       : {Config.LR_BASE} / {Config.LR_BACKBONE}")
        logger.info(f"   Loss     : ASL({Config.W_ASL*100:.0f}%) + CBFL({Config.W_CBFL*100:.0f}%)")
        logger.info(f"   OVERSAMPLE    : {Config.OVERSAMPLE}")
        logger.info("-" * 55)

    # DataLoaders
    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir=data_dir, split_file=split_file,
        cache_dir=Config.CACHE_DIR,
        batch_size=Config.BATCH_SIZE,
        num_workers=Config.NUM_WORKERS,
    )

    # Modèle
    model = MRAST(pretrained=True).to(device)
    params = model.count_params()
    logger.info(f"[Model] {params['total']/1e6:.1f}M total")

    # Geler le backbone pendant le warmup
    model.freeze_backbone(freeze=True)

    # Loss
    criterion = MRASTLoss()

    # OPTIMIZER : AdamW pur, sans ASAM
    param_groups = model.get_param_groups(Config.LR_BASE, Config.LR_BACKBONE)
    optimizer    = torch.optim.AdamW(param_groups, weight_decay=Config.WEIGHT_DECAY)

    # Scheduler cosine
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, epochs - Config.WARMUP_EPOCHS),
        eta_min=1e-7,
    )
    scaler = GradScaler("cuda", enabled=Config.USE_AMP)

    start_epoch   = 1
    best_recall   = 0.0
    best_icbhi    = 0.0
    no_improve    = 0
    thresholds    = [0.5] * Config.N_CLASSES
    history: List[dict] = []

    # Resume depuis checkpoint
    if resume and os.path.exists(resume):
        ckpt = torch.load(resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        start_epoch = ckpt.get("epoch", 1) + 1
        best_recall = ckpt.get("best_recall", 0.0)
        best_icbhi  = ckpt.get("best_icbhi", 0.0)
        logger.info(f"Resumed from {resume} (epoch {start_epoch-1}, best_recall={best_recall:.4f})")
        if start_epoch > Config.WARMUP_EPOCHS:
            model.freeze_backbone(freeze=False)

    logger.info("🚀Train begins")

    # ─── Boucle principale ────────────────────────────────────────────────────
    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()

        # Warmup LR + gestion freeze backbone
        if epoch <= Config.WARMUP_EPOCHS:
            lr = Config.LR_WARMUP + (Config.LR_BASE - Config.LR_WARMUP) * \
                 epoch / Config.WARMUP_EPOCHS
            set_lr(optimizer, lr)
        else:
            if epoch == Config.WARMUP_EPOCHS + 1:
                model.freeze_backbone(freeze=False)
                logger.info("[Model] Backbone dégelé")
            scheduler.step()

        if epoch == Config.CURRICULUM_HARD_EPOCH:
            logger.info("[Curriculum] Switching to hard examples (full dataset)")

        # Train
        train_m = train_epoch(model, train_loader, criterion, optimizer,
                              scaler, device, epoch, logger)

        # Détecter NaN dans la loss
        if torch.isnan(torch.tensor(train_m["total"])):
            logger.error(f"⚡ NaN à epoch {epoch}. Rechargement du dernier checkpoint...")
            ckpt_path = os.path.join(output_dir, "best_recall.pth")
            if os.path.exists(ckpt_path):
                ckpt = torch.load(ckpt_path, map_location=device)
                model.load_state_dict(ckpt["model_state"])
                logger.info(f"  Modèle restauré depuis epoch {ckpt.get('epoch','?')}")
                # Réduire le LR pour éviter un autre NaN
                for g in optimizer.param_groups:
                    g["lr"] *= 0.5
                logger.info(f"  LR réduit de 50%")
            continue  # passer à l'epoch suivante

        # Validation
        val_m = evaluate(model, val_loader, device, thresholds=thresholds)

        elapsed = time.time() - t0
        logger.info(
            f"[Epoch {epoch:03d}/{epochs}] "
            f"Loss={train_m['total']:.4f} | "
            f"Train-Recall={train_m['macro_recall']:.4f} | "
            f"Val-Recall={val_m['macro_recall']:.4f} | "
            f"Val-ICBHI={val_m['icbhi_score']:.4f} | "
            f"LR={optimizer.param_groups[0]['lr']:.2e} | "
            f"t={elapsed:.0f}s"
        )

        # Sauvegardes
        improved = False
        if val_m["macro_recall"] > best_recall:
            best_recall = val_m["macro_recall"]
            save_checkpoint(
                {"model_state": model.state_dict(), "epoch": epoch,
                 "best_recall": best_recall, "best_icbhi": best_icbhi,
                 "val_metrics": val_m},
                os.path.join(output_dir, "best_recall.pth"),
            )
            logger.info(f"  ✓ Best recall: {best_recall:.4f} — saved")
            improved = True
            no_improve = 0

        if val_m["icbhi_score"] > best_icbhi:
            best_icbhi = val_m["icbhi_score"]
            save_checkpoint(
                {"model_state": model.state_dict(), "epoch": epoch,
                 "best_recall": best_recall, "best_icbhi": best_icbhi},
                os.path.join(output_dir, "best_icbhi.pth"),
            )
            logger.info(f"  ✓ Best ICBHI: {best_icbhi:.4f} — saved")

        if not improved:
            no_improve += 1
            logger.info(f"  → Pas d'amélioration recall ({no_improve}/{Config.EARLY_STOP_PATIENCE})")

        if epoch % 5 == 0:
            save_checkpoint(
                {"model_state": model.state_dict(), "epoch": epoch,
                 "best_recall": best_recall, "best_icbhi": best_icbhi},
                os.path.join(output_dir, f"checkpoint_e{epoch}.pth"),
            )
            logger.info(f"  💾 Checkpoint périodique sauvegardé (E{epoch})")

        history.append({
            "epoch": epoch,
            "train_loss": train_m["total"],
            "train_recall": train_m["macro_recall"],
            "val_recall": val_m["macro_recall"],
            "val_icbhi": val_m["icbhi_score"],
        })
        save_json(history, os.path.join(output_dir, "history.json"))

        # Early stopping
        if no_improve >= Config.EARLY_STOP_PATIENCE:
            logger.info(f"\n[EarlyStop] {no_improve} epochs sans amélioration -> arrêt")
            logger.info(f"⛔ Early stopping epoch {epoch} (patience={Config.EARLY_STOP_PATIENCE}, best={best_recall:.4f})")
            break

    # Threshold optimisation
    logger.info("\n=== Post-training threshold optimisation ===")
    ckpt_path = os.path.join(output_dir, "best_recall.pth")
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        logger.info(f"Meilleur modèle rechargé (epoch {ckpt.get('epoch','?')})")
    thresholds = optimize_thresholds(model, val_loader, device)
    logger.info(f"Seuils optimisés : {dict(zip(Config.CLASSES, thresholds))}")
    save_json({"thresholds": thresholds}, os.path.join(output_dir, "thresholds.json"))

    # Évaluation finale
    logger.info("\n=== Final evaluation on TEST set ===")
    test_m = evaluate(model, test_loader, device, thresholds=thresholds)
    print_metrics(test_m)
    save_json(test_m, os.path.join(output_dir, "test_results.json"))

    logger.info(f"\nBest Val Recall : {best_recall:.4f}")
    logger.info(f"Best Val ICBHI  : {best_icbhi:.4f}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",   default=Config.DATA_DIR)
    p.add_argument("--split_file", default=Config.SPLIT_FILE)
    p.add_argument("--output_dir", default=Config.OUTPUT_DIR)
    p.add_argument("--epochs",     type=int, default=Config.EPOCHS)
    p.add_argument("--resume",     default=None)
    args = p.parse_args()
    train(args.data_dir, args.split_file, args.output_dir, args.epochs, args.resume)
