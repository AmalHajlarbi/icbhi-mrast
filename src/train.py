"""
train.py v6 — Stratégie anti-overfitting corrigée

CORRECTIONS vs v5 (qui produisait gap=0.62) :

1. CyclicLR au lieu d'OneCycleLR
   OneCycleLR pousse le LR jusqu'à 5e-5 dès l'epoch 6 → backbone surfit.
   CyclicLR oscille entre 1e-6 et 3e-5 → montée douce, descente régulière.

2. Dégel ultra-progressif via Config.UNFREEZE_SCHEDULE
   v5 : epoch 10 → full backbone → gap 0.26→0.62 instantanément
   v6 : epoch 12→2 couches, 16→4, 22→8, 28→12 (full)

3. Poids différenciés par groupe :
   Backbone : weight_decay=5e-3 → régularisation L2 forte
   Tête     : weight_decay=1e-4 → peut s'adapter librement

4. Critère de sauvegarde : ICBHI (Se+Sp)/2
   v5 sauvegardait sur recall seul → epoch 16 (val=0.44, train=0.82)
   v6 sauvegarde sur ICBHI → modèle plus équilibré

5. Val ratio 20% → signal de validation moins bruité (était 15%)

6. Arrêt anticipé si gap > 0.4 ET no_improve > 5
   Reload du meilleur checkpoint et réduction LR de 50%
   Au lieu de continuer à mémoriser pendant 25 epochs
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
from model import MRAST
from loss import MRASTLoss
from eval import evaluate, optimize_thresholds, print_metrics
from utils import set_seed, get_logger, save_checkpoint, gpu_mem_report, save_json


# ─── Train step ───────────────────────────────────────────────────────────────

def train_step(model, batch, criterion, optimizer, scaler, device,
               grad_accum, step_idx):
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
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=Config.GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()

    return {k: v * grad_accum for k, v in bd.items()}


# ─── Train epoch ─────────────────────────────────────────────────────────────

def train_epoch(model, loader, criterion, optimizer, scaler,
                scheduler, device, epoch, logger):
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
            logger.error(f"  ⚡ NaN step {step_idx}")
            break

        # CyclicLR : step à chaque batch (pas à chaque epoch)
        if scheduler is not None and isinstance(
            scheduler, torch.optim.lr_scheduler.CyclicLR
        ):
            scheduler.step()

        with torch.no_grad():
            mel = feats["mel"].to(device)
            with autocast("cuda", enabled=Config.USE_AMP):
                logits, _ = model(mel)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

        if (step_idx + 1) % max(1, n // 4) == 0:
            logger.info(
                f"  Epoch {epoch} [{step_idx+1}/{n}] "
                f"loss={running['total']/(step_idx+1):.4f}  "
                f"sr={running['soft_recall']/(step_idx+1):.4f}  "
                f"lr_bb={optimizer.param_groups[0]['lr']:.1e}  "
                f"{gpu_mem_report()}"
            )

    tr_recall = recall_score(all_labels, all_preds, average="macro", zero_division=0)
    avg = {k: v / n for k, v in running.items()}
    avg["macro_recall"] = tr_recall
    return avg


# ─── Entraînement principal ───────────────────────────────────────────────────

def train(data_dir=Config.DATA_DIR, split_file=Config.SPLIT_FILE,
          output_dir=Config.OUTPUT_DIR, epochs=Config.EPOCHS,
          resume: Optional[str] = None) -> None:

    set_seed(Config.SEED)
    Config.make_dirs()
    logger = get_logger("mrast_v6", os.path.join(output_dir, "train_v6.log"))
    device = torch.device(Config.DEVICE)

    logger.info(f"Device: {device}  |  AMP: {Config.USE_AMP}")
    logger.info("🚀 Lancement de l'entraînement v6...")
    logger.info(f"   Optimizer : AdamW + GradClip={Config.GRAD_CLIP}")
    logger.info(f"   Scheduler : CyclicLR [{Config.CYCLIC_BASE_LR:.0e}→{Config.CYCLIC_MAX_LR:.0e}]")
    logger.info(f"   Epochs    : {epochs} (patience={Config.EARLY_STOP_PATIENCE})")
    logger.info(f"   Batch eff.: {Config.BATCH_SIZE * Config.GRAD_ACCUM}")
    logger.info(f"   LR base/bb: {Config.LR_BASE} / {Config.LR_BACKBONE}")
    logger.info(f"   WD base/bb: {Config.WEIGHT_DECAY} / {Config.WEIGHT_DECAY_BACKBONE}")
    logger.info(f"   Loss      : ASL({Config.W_ASL:.0%})+CBFL({Config.W_CBFL:.0%})+SoftRecall({Config.W_SOFT_RECALL:.0%})")
    logger.info(f"   Oversample: {Config.OVERSAMPLE}")
    logger.info(f"   Dropout   : {Config.DROPOUT}")
    logger.info(f"   LabelSmooth: {Config.LABEL_SMOOTHING}")
    logger.info(f"   Val ratio : {Config.VAL_RATIO:.0%}")
    logger.info(f"   Unfreeze  : {Config.UNFREEZE_SCHEDULE}")
    logger.info("-" * 55)

    # DataLoaders avec val_ratio=20%
    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir=data_dir, split_file=split_file,
        cache_dir=Config.CACHE_DIR,
        batch_size=Config.BATCH_SIZE,
        num_workers=Config.NUM_WORKERS,
        val_ratio=Config.VAL_RATIO,
    )

    # Modèle
    model  = MRAST(pretrained=True).to(device)
    params = model.count_params()
    logger.info(f"[Model] {params['total']/1e6:.1f}M total")

    model.freeze_backbone(freeze=True)

    criterion = MRASTLoss()

    # Optimizer avec WD différencié backbone / tête
    param_groups = model.get_param_groups(Config.LR_BASE, Config.LR_BACKBONE)
    optimizer    = torch.optim.AdamW(param_groups)

    # CORRECTION 1 : CyclicLR triangulaire
    # step_size_up en batches (50 batches ≈ ~1 epoch avec batch=16, GRAD_ACCUM=2)
    n_batches_per_epoch = len(train_loader)
    scheduler = torch.optim.lr_scheduler.CyclicLR(
        optimizer,
        base_lr=Config.CYCLIC_BASE_LR,
        max_lr=Config.CYCLIC_MAX_LR,
        step_size_up=Config.CYCLIC_STEP_UP,
        mode="triangular2",   # amplitude décroissante au fil des cycles
        cycle_momentum=False,
    )

    scaler = GradScaler("cuda", enabled=Config.USE_AMP)

    start_epoch  = 1
    best_recall  = 0.0
    best_icbhi   = 0.0
    no_improve   = 0
    thresholds   = [0.5] * Config.N_CLASSES
    history: List[dict] = []

    # Resume
    if resume and os.path.exists(resume):
        ckpt = torch.load(resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        start_epoch = ckpt.get("epoch", 1) + 1
        best_recall = ckpt.get("best_recall", 0.0)
        best_icbhi  = ckpt.get("best_icbhi",  0.0)
        logger.info(f"Resumed epoch {start_epoch-1}")

    logger.info("🚀 Train begins")

    # ─── Boucle principale ────────────────────────────────────────────────────
    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()

        # CORRECTION 2 : dégel ultra-progressif via schedule
        if epoch in Config.UNFREEZE_SCHEDULE:
            n_couches = Config.UNFREEZE_SCHEDULE[epoch]
            model.unfreeze_top_n(n_couches)
            logger.info(f"  [Unfreeze] Epoch {epoch} → {n_couches} couches dégelées")

        # Warmup LR manuel (epochs 1..WARMUP)
        if epoch <= Config.WARMUP_EPOCHS:
            lr_warmup = Config.LR_WARMUP + (Config.LR_BASE - Config.LR_WARMUP) * \
                        epoch / Config.WARMUP_EPOCHS
            for g in optimizer.param_groups:
                # Ne pas augmenter le LR du backbone pendant le warmup
                if g.get("weight_decay") == Config.WEIGHT_DECAY_BACKBONE:
                    g["lr"] = Config.LR_BACKBONE
                else:
                    g["lr"] = lr_warmup

        # Train
        train_m = train_epoch(model, train_loader, criterion, optimizer,
                               scaler, scheduler, device, epoch, logger)

        if torch.isnan(torch.tensor(train_m["total"])):
            logger.error(f"⚡ NaN epoch {epoch} — skip")
            continue

        # Validation
        val_m = evaluate(model, val_loader, device, thresholds=thresholds)

        elapsed = time.time() - t0
        gap     = train_m["macro_recall"] - val_m["macro_recall"]

        logger.info(
            f"[Epoch {epoch:03d}/{epochs}] "
            f"Loss={train_m['total']:.4f} | "
            f"Train-R={train_m['macro_recall']:.4f} | "
            f"Val-R={val_m['macro_recall']:.4f} | "
            f"Val-Sp={val_m['specificity']:.4f} | "
            f"Val-ICBHI={val_m['icbhi_score']:.4f} | "
            f"Gap={gap:.3f} | "
            f"t={elapsed:.0f}s"
        )

        if gap > 0.25:
            logger.warning(f"  ⚠ Overfitting gap={gap:.3f}")

        # CORRECTION 4 : sauvegarder sur ICBHI si Config.SAVE_ON_ICBHI
        metric_val = val_m["icbhi_score"] if Config.SAVE_ON_ICBHI else val_m["macro_recall"]
        metric_ref = best_icbhi           if Config.SAVE_ON_ICBHI else best_recall

        improved = False
        if metric_val > metric_ref:
            if Config.SAVE_ON_ICBHI:
                best_icbhi = metric_val
            else:
                best_recall = metric_val
            save_checkpoint(
                {"model_state": model.state_dict(), "epoch": epoch,
                 "best_recall": best_recall, "best_icbhi": best_icbhi,
                 "val_metrics": val_m},
                os.path.join(output_dir, "best_recall.pth"),
            )
            logger.info(f"  ✓ Best {'ICBHI' if Config.SAVE_ON_ICBHI else 'recall'}: "
                        f"{metric_val:.4f} ({metric_val*100:.2f}%) — saved")
            improved   = True
            no_improve = 0

        # Toujours sauvegarder le meilleur ICBHI séparément
        if val_m["icbhi_score"] > best_icbhi and not (Config.SAVE_ON_ICBHI and improved):
            best_icbhi = val_m["icbhi_score"]
            save_checkpoint(
                {"model_state": model.state_dict(), "epoch": epoch,
                 "best_recall": best_recall, "best_icbhi": best_icbhi},
                os.path.join(output_dir, "best_icbhi.pth"),
            )
            logger.info(f"  ✓ Best ICBHI: {best_icbhi:.4f} — saved")

        if val_m["macro_recall"] > best_recall:
            best_recall = val_m["macro_recall"]

        if not improved:
            no_improve += 1
            logger.info(f"  → Pas d'amélioration ({no_improve}/{Config.EARLY_STOP_PATIENCE})")

        # CORRECTION 6 : arrêt anticipé si surfit sévère + stagnation
        # Recharger le checkpoint et réduire le LR
        if gap > 0.40 and no_improve >= 5:
            logger.warning(
                f"  🔄 Surfit sévère (gap={gap:.3f}) + {no_improve} epochs sans amélioration"
            )
            ckpt_path = os.path.join(output_dir, "best_recall.pth")
            if os.path.exists(ckpt_path):
                ckpt = torch.load(ckpt_path, map_location=device)
                model.load_state_dict(ckpt["model_state"])
                logger.info(f"     Modèle restauré (epoch {ckpt.get('epoch','?')})")
            for g in optimizer.param_groups:
                g["lr"] *= 0.5
            logger.info(f"     LR réduit de 50%")
            no_improve = 0  # reset pour continuer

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
            "gap":          gap,
        })
        save_json(history, os.path.join(output_dir, "history.json"))

        if no_improve >= Config.EARLY_STOP_PATIENCE:
            logger.info(f"[EarlyStop] {no_improve} epochs → arrêt")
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

    logger.info("\n=== Final evaluation on TEST set ===")
    test_m = evaluate(model, test_loader, device, thresholds=thresholds)
    print_metrics(test_m, "v6 — Résultats TEST SET ICBHI 2017")
    save_json(test_m, os.path.join(output_dir, "test_results.json"))

    logger.info(f"\nBest Val Recall : {best_recall:.4f} ({best_recall*100:.2f}%)")
    logger.info(f"Best Val ICBHI  : {best_icbhi:.4f} ({best_icbhi*100:.2f}%)")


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
