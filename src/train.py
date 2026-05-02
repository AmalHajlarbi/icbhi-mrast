"""
train.py v5 — OneCycleLR + dégel progressif optimisé + early stopping sur recall

MODIFICATIONS v5 :
  [G] OneCycleLR remplace CosineAnnealingLR
      - Le LR descend trop vite avec cosine => modèle bloqué dans un minimum local
      - OneCycleLR monte vers max_lr puis descend progressivement => meilleure exploration
  [C/D] LR_BASE=5e-5, LR_BACKBONE=2e-6 (alignés avec config v5)
  [J] GRAD_CLIP=1.0 (moins restrictif => gradients utiles préservés)
  Dégel progressif conservé et adapté au nouveau warmup_epochs=5
  Early stopping sur val_macro_recall (inchangé, déjà optimal)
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


# --- Train step --------------------------------------------------------------

def train_step(model, batch, criterion, optimizer, scaler, device,
               grad_accum, step_idx) -> Dict[str, float]:
    """
    Un pas d'entraînement avec AdamW + gradient clipping.
    GRAD_CLIP=1.0 (v5) au lieu de 0.5 : les gradients des classes rares
    sont naturellement petits et ne doivent pas être coupés.
    """
    feats, labels = batch
    mel = feats["mel"].to(device)
    y   = labels.to(device)

    with autocast("cuda", enabled=Config.USE_AMP):
        logits, proto = model(mel)
        loss, bd      = criterion(logits, proto, y)
        loss          = loss / grad_accum

    scaler.scale(loss).backward()

    if (step_idx + 1) % grad_accum == 0:
        scaler.unscale_(optimizer)
        # [MODIF J] GRAD_CLIP=1.0 : valeur standard pour les transformers audio
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=Config.GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()

    return {k: v * grad_accum for k, v in bd.items()}


# --- Train epoch -------------------------------------------------------------

def train_epoch(model, loader, criterion, optimizer, scaler, device, epoch, logger,
                scheduler=None):
    model.train()
    running = {k: 0.0 for k in ["total", "asl", "cbfl", "soft_recall"]}
    all_preds, all_labels = [], []
    n = len(loader)

    for step_idx, (feats, labels) in enumerate(loader):
        bd = train_step(model, (feats, labels), criterion, optimizer,
                        scaler, device, Config.GRAD_ACCUM, step_idx)
        for k in running:
            running[k] += bd.get(k, 0.0)

        if torch.isnan(torch.tensor(bd["total"])):
            logger.error(f"  NaN au step {step_idx} ! Arrêt de l'epoch.")
            break

        # [MODIF G] OneCycleLR : step APRÈS chaque batch (pas après chaque epoch)
        if scheduler is not None and Config.USE_ONE_CYCLE:
            if (step_idx + 1) % Config.GRAD_ACCUM == 0:
                scheduler.step()

        with torch.no_grad():
            with autocast("cuda", enabled=Config.USE_AMP):
                logits, _ = model(feats["mel"].to(device))
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

        if (step_idx + 1) % max(1, n // 4) == 0:
            logger.info(
                f"  Epoch {epoch} [{step_idx+1}/{n}] "
                f"loss={running['total']/(step_idx+1):.4f}  "
                f"soft_recall={running['soft_recall']/(step_idx+1):.4f}  "
                f"{gpu_mem_report()}"
            )

    from sklearn.metrics import recall_score
    tr_recall = recall_score(all_labels, all_preds, average="macro", zero_division=0)
    avg = {k: v / n for k, v in running.items()}
    avg["macro_recall"] = tr_recall
    return avg


# --- LR setter ---------------------------------------------------------------

def set_lr(optimizer, lr):
    for g in optimizer.param_groups:
        g["lr"] = lr


def _unfreeze_top_layers(model, n_layers: int):
    """Dégèle les n_layers dernières couches du backbone AST."""
    if not getattr(model, "use_ast", False):
        model.freeze_backbone(freeze=False)
        return
    for p in model.backbone.parameters():
        p.requires_grad = False
    layers = list(model.backbone.layer)
    for layer in layers[-n_layers:]:
        for p in layer.parameters():
            p.requires_grad = True


# --- Entraînement principal --------------------------------------------------

def train(data_dir=Config.DATA_DIR, split_file=Config.SPLIT_FILE,
          output_dir=Config.OUTPUT_DIR, epochs=Config.EPOCHS,
          resume: Optional[str] = None) -> None:

    set_seed(Config.SEED)
    Config.make_dirs()
    logger = get_logger("mrast", os.path.join(output_dir, "train.log"))
    device = torch.device(Config.DEVICE)

    logger.info(f"Device: {device}  |  AMP: {Config.USE_AMP}")

    logger.info("Lancement de l'entraînement v5...")
    logger.info(f"   Optimizer : AdamW + GradClip={Config.GRAD_CLIP}")
    logger.info(f"   Scheduler : {'OneCycleLR' if Config.USE_ONE_CYCLE else 'CosineAnnealingLR'}")
    logger.info(f"   Epochs    : {epochs} (patience={Config.EARLY_STOP_PATIENCE})")
    logger.info(f"   Batch eff.: {Config.BATCH_SIZE * Config.GRAD_ACCUM}")
    logger.info(f"   LR        : {Config.LR_BASE} / {Config.LR_BACKBONE}")
    logger.info(f"   Loss      : ASL({Config.W_ASL*100:.0f}%) + CBFL({Config.W_CBFL*100:.0f}%) + SoftRecall({Config.W_SOFT_RECALL*100:.0f}%)")
    logger.info(f"   Oversample: {Config.OVERSAMPLE}")
    logger.info(f"   Dropout   : {Config.DROPOUT}")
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

    # Loss v5
    criterion = MRASTLoss()

    # Groupes de paramètres avec weight decay différencié
    param_groups = model.get_param_groups(Config.LR_BASE, Config.LR_BACKBONE)
    for g in param_groups:
        if g["lr"] == Config.LR_BACKBONE:
            g["weight_decay"] = Config.WEIGHT_DECAY       # backbone: WD modéré
        else:
            g["weight_decay"] = Config.WEIGHT_DECAY / 5   # tête: WD faible
    optimizer = torch.optim.AdamW(param_groups)

    # [MODIF G] Scheduler
    # OneCycleLR : max_lr=LR_BASE, pct_start=0.1 (10% du temps en montée LR)
    # steps_per_epoch = len(train_loader) // GRAD_ACCUM
    # total_steps = steps_per_epoch * epochs
    # Avantage : LR élevé maintenu sur 40-50% de l'entraînement
    # => exploration plus large de l'espace des paramètres
    # => meilleure sortie des minima locaux (ex: "tout Normal")
    steps_per_epoch = max(1, len(train_loader) // Config.GRAD_ACCUM)
    total_steps     = steps_per_epoch * epochs

    if Config.USE_ONE_CYCLE:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=[Config.LR_BASE, Config.LR_BASE],   # même max pour les 2 groupes
            total_steps=total_steps,
            pct_start=0.10,       # 10% montée, 90% descente
            anneal_strategy="cos",
            div_factor=10.0,      # LR initial = max_lr / 10
            final_div_factor=100, # LR final = max_lr / 1000
        )
    else:
        # Fallback cosine si USE_ONE_CYCLE=False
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
        logger.info(f"Resumed from {resume} (epoch {start_epoch-1})")
        if start_epoch > Config.WARMUP_EPOCHS:
            model.freeze_backbone(freeze=False)

    logger.info("Train begins")

    # --- Boucle principale ---------------------------------------------------
    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()

        # Warmup LR + dégel progressif du backbone
        # [MODIF] Warmup réduit à 5 epochs (backbone AST déjà pré-entraîné)
        if epoch <= Config.WARMUP_EPOCHS and not Config.USE_ONE_CYCLE:
            lr = Config.LR_WARMUP + (Config.LR_BASE - Config.LR_WARMUP) * \
                 epoch / Config.WARMUP_EPOCHS
            set_lr(optimizer, lr)

        # Dégel progressif (même logique, adapté warmup=5)
        if epoch == Config.WARMUP_EPOCHS + 1:
            _unfreeze_top_layers(model, n_layers=2)
            logger.info("[Model] Backbone: 2 dernières couches dégelées")
        elif epoch == Config.WARMUP_EPOCHS + 3:
            _unfreeze_top_layers(model, n_layers=4)
            logger.info("[Model] Backbone: 4 dernières couches dégelées")
        elif epoch == Config.WARMUP_EPOCHS + 6:
            model.freeze_backbone(freeze=False)
            logger.info("[Model] Backbone: toutes les couches dégelées")

        # Scheduler epoch-level pour cosine (OneCycleLR est step-level dans train_epoch)
        if not Config.USE_ONE_CYCLE and epoch > Config.WARMUP_EPOCHS:
            scheduler.step()

        # Train
        train_m = train_epoch(
            model, train_loader, criterion, optimizer, scaler, device, epoch, logger,
            scheduler=scheduler if Config.USE_ONE_CYCLE else None
        )

        # Détecter NaN
        if torch.isnan(torch.tensor(train_m["total"])):
            logger.error(f"NaN à epoch {epoch}. Rechargement du dernier checkpoint...")
            ckpt_path = os.path.join(output_dir, "best_recall.pth")
            if os.path.exists(ckpt_path):
                ckpt = torch.load(ckpt_path, map_location=device)
                model.load_state_dict(ckpt["model_state"])
                for g in optimizer.param_groups:
                    g["lr"] *= 0.5
                logger.info("  LR réduit de 50%")
            continue

        # Validation
        val_m = evaluate(model, val_loader, device, thresholds=thresholds)

        elapsed = time.time() - t0
        cur_lr = optimizer.param_groups[0]["lr"]
        logger.info(
            f"[Epoch {epoch:03d}/{epochs}] "
            f"Loss={train_m['total']:.4f} | "
            f"Train-Recall={train_m['macro_recall']:.4f} | "
            f"Val-Recall={val_m['macro_recall']:.4f} | "
            f"Val-ICBHI={val_m['icbhi_score']:.4f} | "
            f"LR={cur_lr:.2e} | "
            f"t={elapsed:.0f}s"
        )

        # Gap train/val pour détecter l'overfitting
        gap = train_m["macro_recall"] - val_m["macro_recall"]
        if gap > 0.20:
            logger.warning(f"  ⚠ Overfitting détecté : gap train-val = {gap:.3f}")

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
            logger.info(f"  Best recall: {best_recall:.4f} — saved")
            improved = True
            no_improve = 0

        if val_m["icbhi_score"] > best_icbhi:
            best_icbhi = val_m["icbhi_score"]
            save_checkpoint(
                {"model_state": model.state_dict(), "epoch": epoch,
                 "best_recall": best_recall, "best_icbhi": best_icbhi},
                os.path.join(output_dir, "best_icbhi.pth"),
            )
            logger.info(f"  Best ICBHI: {best_icbhi:.4f} — saved")

        if not improved:
            no_improve += 1
            logger.info(f"  -> Pas d'amélioration recall ({no_improve}/{Config.EARLY_STOP_PATIENCE})")

        if epoch % 5 == 0:
            save_checkpoint(
                {"model_state": model.state_dict(), "epoch": epoch,
                 "best_recall": best_recall, "best_icbhi": best_icbhi},
                os.path.join(output_dir, f"checkpoint_e{epoch}.pth"),
            )

        history.append({
            "epoch": epoch,
            "train_loss": train_m["total"],
            "train_recall": train_m["macro_recall"],
            "val_recall": val_m["macro_recall"],
            "val_icbhi": val_m["icbhi_score"],
            "lr": cur_lr,
            "overfitting_gap": float(train_m["macro_recall"] - val_m["macro_recall"]),
        })
        save_json(history, os.path.join(output_dir, "history.json"))

        if no_improve >= Config.EARLY_STOP_PATIENCE:
            logger.info(f"\n[EarlyStop] {no_improve} epochs sans amélioration -> arrêt")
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
