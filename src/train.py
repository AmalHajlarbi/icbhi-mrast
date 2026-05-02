"""
train.py — Entraînement BiLSTM ICBHI
Objectif : Macro Recall > 60%

ANTI-OVERFITTING :
  1. Architecture légère (~3M params) → moins de risque
  2. Label smoothing dans la loss → confiance bornée
  3. Dropout CNN + LSTM + Classifier
  4. Scheduler ReduceLROnPlateau → ralentit si stagnation
  5. Early stopping sur Val Macro Recall (patience=20)
  6. Gradient clipping = 1.0 (standard LSTM)
"""

import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from sklearn.metrics import recall_score

from config import Config
from dataset import get_dataloaders
from model import LSTMClassifier
from loss import LSTMLoss
from eval import evaluate, optimize_thresholds, print_metrics
from utils import set_seed, get_logger, save_checkpoint, gpu_mem_report, save_json


# ─── Train step ───────────────────────────────────────────────────────────────

def train_step(
    model, batch, criterion, optimizer, scaler, device, grad_accum, step_idx
) -> Dict[str, float]:
    feats, labels = batch
    mel  = feats["mel"].to(device)
    mfcc = feats["mfcc"].to(device) if "mfcc" in feats else None
    y    = labels.to(device)

    with autocast("cuda", enabled=Config.USE_AMP):
        logits, proto = model(mel, mfcc)
        loss, bd      = criterion(logits, proto, y)
        loss          = loss / grad_accum

    scaler.scale(loss).backward()

    if (step_idx + 1) % grad_accum == 0:
        scaler.unscale_(optimizer)
        # Clipping LSTM : 1.0 (plus permissif que 0.5 car pas de backbone)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=Config.GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()

    return {k: v * grad_accum for k, v in bd.items()}


# ─── Train epoch ─────────────────────────────────────────────────────────────

def train_epoch(model, loader, criterion, optimizer, scaler, device, epoch, logger):
    model.train()
    running     = {k: 0.0 for k in ["total", "focal", "soft_recall", "asl"]}
    all_preds   = []
    all_labels  = []
    n           = len(loader)

    for step_idx, (feats, labels) in enumerate(loader):
        bd = train_step(model, (feats, labels), criterion, optimizer,
                        scaler, device, Config.GRAD_ACCUM, step_idx)

        for k in running:
            running[k] += bd.get(k, 0.0)

        if torch.isnan(torch.tensor(bd["total"])):
            logger.error(f"  ⚡ NaN step {step_idx}")
            break

        # Prédictions pour le recall train
        with torch.no_grad():
            mel  = feats["mel"].to(device)
            mfcc = feats["mfcc"].to(device) if "mfcc" in feats else None
            with autocast("cuda", enabled=Config.USE_AMP):
                logits, _ = model(mel, mfcc)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

        if (step_idx + 1) % max(1, n // 4) == 0:
            logger.info(
                f"  Epoch {epoch} [{step_idx+1}/{n}] "
                f"loss={running['total']/(step_idx+1):.4f}  "
                f"focal={running['focal']/(step_idx+1):.4f}  "
                f"srecall={running['soft_recall']/(step_idx+1):.4f}  "
                f"{gpu_mem_report()}"
            )

    tr_recall = recall_score(all_labels, all_preds, average="macro", zero_division=0)
    avg = {k: v / n for k, v in running.items()}
    avg["macro_recall"] = tr_recall
    return avg


# ─── Entraînement principal ───────────────────────────────────────────────────

def train(
    data_dir   = Config.DATA_DIR,
    split_file = Config.SPLIT_FILE,
    output_dir = Config.OUTPUT_DIR,
    epochs     = Config.EPOCHS,
    resume: Optional[str] = None,
) -> None:

    set_seed(Config.SEED)
    Config.make_dirs()
    logger = get_logger("lstm", os.path.join(output_dir, "train_lstm.log"))
    device = torch.device(Config.DEVICE)

    logger.info(f"Device: {device}  |  AMP: {Config.USE_AMP}")
    logger.info(f"🚀 Entraînement BiLSTM ICBHI")
    logger.info(f"   Architecture  : CNN → BiLSTM(×{Config.LSTM_LAYERS}) → Attention → FC")
    logger.info(f"   LSTM hidden   : {Config.LSTM_HIDDEN} × 2 (bidirectionnel)")
    logger.info(f"   Optimizer     : AdamW + GradClip={Config.GRAD_CLIP}")
    logger.info(f"   Loss          : Focal({Config.W_FOCAL:.0%}) + SoftRecall({Config.W_SOFT_RECALL:.0%}) + ASL({Config.W_ASL:.0%})")
    logger.info(f"   OVERSAMPLE    : {Config.OVERSAMPLE}")
    logger.info(f"   LR            : {Config.LR_BASE}")
    logger.info("-" * 55)

    # DataLoaders
    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir=data_dir, split_file=split_file,
        cache_dir=Config.CACHE_DIR,
        batch_size=Config.BATCH_SIZE,
        num_workers=Config.NUM_WORKERS,
    )

    # Modèle
    model  = LSTMClassifier().to(device)
    params = model.count_params()
    logger.info(f"[Model] {params['total']/1e6:.2f}M params total (vs 86M AST)")

    # Loss
    criterion = LSTMLoss()

    # Optimizer — un seul groupe LR (pas de backbone)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=Config.LR_BASE,
        weight_decay=Config.WEIGHT_DECAY,
    )

    # ReduceLROnPlateau : réduit le LR si le val recall stagne
    # Plus adapté que CosineAnnealing pour le LSTM sur petit dataset
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",        # maximiser le recall
        factor=0.5,        # divise LR par 2
        patience=8,        # attend 8 epochs
        min_lr=1e-6,
        verbose=True,
    )

    # Warmup manuel (5 epochs)
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=Config.LR_WARMUP / Config.LR_BASE,
        end_factor=1.0,
        total_iters=Config.WARMUP_EPOCHS,
    )

    scaler = GradScaler("cuda", enabled=Config.USE_AMP)

    start_epoch = 1
    best_recall = 0.0
    best_icbhi  = 0.0
    no_improve  = 0
    thresholds  = [0.5] * Config.N_CLASSES
    history: List[dict] = []

    # Resume
    if resume and os.path.exists(resume):
        ckpt = torch.load(resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        start_epoch = ckpt.get("epoch", 1) + 1
        best_recall = ckpt.get("best_recall", 0.0)
        best_icbhi  = ckpt.get("best_icbhi",  0.0)
        logger.info(f"Resumed epoch {start_epoch-1} (best_recall={best_recall:.4f})")

    logger.info("🚀 Train begins")

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()

        # Warmup
        if epoch <= Config.WARMUP_EPOCHS:
            warmup_scheduler.step()
            current_lr = optimizer.param_groups[0]["lr"]
            logger.info(f"  Warmup epoch {epoch} → LR={current_lr:.2e}")

        # Train
        train_m = train_epoch(model, train_loader, criterion, optimizer,
                               scaler, device, epoch, logger)

        if torch.isnan(torch.tensor(train_m["total"])):
            logger.error(f"⚡ NaN epoch {epoch} — skip")
            continue

        # Validation
        val_m = evaluate(model, val_loader, device, thresholds=thresholds)

        # Scheduler ReduceLROnPlateau (après warmup)
        if epoch > Config.WARMUP_EPOCHS:
            scheduler.step(val_m["macro_recall"])

        elapsed = time.time() - t0
        logger.info(
            f"[Epoch {epoch:03d}/{epochs}] "
            f"Loss={train_m['total']:.4f} | "
            f"Train-R={train_m['macro_recall']:.4f} | "
            f"Val-R={val_m['macro_recall']:.4f} | "
            f"Val-Sp={val_m['specificity']:.4f} | "
            f"Val-ICBHI={val_m['icbhi_score']:.4f} | "
            f"LR={optimizer.param_groups[0]['lr']:.2e} | "
            f"t={elapsed:.0f}s"
        )

        # Gap train/val — détection overfitting
        gap = train_m["macro_recall"] - val_m["macro_recall"]
        if gap > 0.20:
            logger.warning(f"  ⚠️  Overfitting gap={gap:.3f} (train-val recall)")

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
            logger.info(f"  ✓ Best recall: {best_recall:.4f} ({best_recall*100:.2f}%) — saved")
            improved  = True
            no_improve = 0

        if val_m["icbhi_score"] > best_icbhi:
            best_icbhi = val_m["icbhi_score"]
            save_checkpoint(
                {"model_state": model.state_dict(), "epoch": epoch,
                 "best_recall": best_recall, "best_icbhi": best_icbhi},
                os.path.join(output_dir, "best_icbhi.pth"),
            )
            logger.info(f"  ✓ Best ICBHI: {best_icbhi:.4f} ({best_icbhi*100:.2f}%) — saved")

        if not improved:
            no_improve += 1
            logger.info(f"  → Pas d'amélioration ({no_improve}/{Config.EARLY_STOP_PATIENCE})")

        if epoch % 10 == 0:
            save_checkpoint(
                {"model_state": model.state_dict(), "epoch": epoch,
                 "best_recall": best_recall, "best_icbhi": best_icbhi},
                os.path.join(output_dir, f"checkpoint_e{epoch}.pth"),
            )

        history.append({
            "epoch":        epoch,
            "train_loss":   train_m["total"],
            "train_recall": train_m["macro_recall"],
            "val_recall":   val_m["macro_recall"],
            "val_sp":       val_m["specificity"],
            "val_icbhi":    val_m["icbhi_score"],
            "lr":           optimizer.param_groups[0]["lr"],
        })
        save_json(history, os.path.join(output_dir, "history.json"))

        if no_improve >= Config.EARLY_STOP_PATIENCE:
            logger.info(f"[EarlyStop] {no_improve} epochs sans amélioration → arrêt")
            break

    # Optimisation seuils post-training
    logger.info("\n=== Post-training threshold optimisation ===")
    ckpt_path = os.path.join(output_dir, "best_recall.pth")
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        logger.info(f"Best model loaded (epoch {ckpt.get('epoch','?')})")

    thresholds = optimize_thresholds(model, val_loader, device)
    logger.info(f"Seuils optimisés : {dict(zip(Config.CLASSES, thresholds))}")
    save_json({"thresholds": thresholds}, os.path.join(output_dir, "thresholds.json"))

    # Évaluation finale
    logger.info("\n=== Final evaluation on TEST set ===")
    test_m = evaluate(model, test_loader, device, thresholds=thresholds)
    print_metrics(test_m, "BiLSTM — Résultats TEST SET ICBHI 2017")
    save_json(test_m, os.path.join(output_dir, "test_results.json"))

    logger.info(f"\nBest Val Recall : {best_recall:.4f} ({best_recall*100:.2f}%)")
    logger.info(f"Best Val ICBHI  : {best_icbhi:.4f} ({best_icbhi*100:.2f}%)")
    logger.info(f"Objectif        : Macro Recall > 60% — {'✅ ATTEINT' if best_recall > 0.60 else '⏳ continuer'}")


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
