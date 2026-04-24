"""
train.py v6 — Entraînement AST simple (proche du papier AST+SAM)
"""

import os, time
from typing import Dict, List, Optional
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


def train_step(model, batch, criterion, optimizer, scaler, device, grad_accum, step_idx):
    feats, labels = batch
    mel = feats["mel"].to(device)
    y   = labels.to(device)

    with autocast("cuda", enabled=Config.USE_AMP):
        logits, proto = model(mel)
        loss, bd      = criterion(logits, proto, y)
        loss          = loss / max(grad_accum, 1)

    scaler.scale(loss).backward()

    if (step_idx + 1) % max(grad_accum, 1) == 0:
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=Config.GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()

    return {k: v * max(grad_accum, 1) for k, v in bd.items()}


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

        if torch.isnan(torch.tensor(bd["total"])):
            logger.error(f"  ⚡ NaN step {step_idx}!")
            break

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
                f"{gpu_mem_report()}"
            )

    from sklearn.metrics import recall_score
    tr_recall = recall_score(all_labels, all_preds, average="macro", zero_division=0)
    avg = {k: v/n for k, v in running.items()}
    avg["macro_recall"] = tr_recall
    return avg


def set_lr(optimizer, lr):
    for g in optimizer.param_groups:
        g["lr"] = lr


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
        logger.info(f"🚀 {props.name}  ({props.total_memory/1e9:.1f} GB)")
    logger.info(f"   Modèle   : AST simple (architecture papier)")
    logger.info(f"   Optimizer: AdamW + GradClip={Config.GRAD_CLIP}")
    logger.info(f"   Epochs   : {epochs} (patience={Config.EARLY_STOP_PATIENCE})")
    logger.info(f"   Batch    : {Config.BATCH_SIZE}")
    logger.info(f"   LR       : {Config.LR_BASE}")
    logger.info(f"   Loss     : ASL seule")
    logger.info(f"   OVERSAMPLE: WeightedSampler {Config.SAMPLER_WEIGHTS}")
    logger.info("-" * 55)

    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir=data_dir, split_file=split_file,
        cache_dir=Config.CACHE_DIR,
        batch_size=Config.BATCH_SIZE,
        num_workers=Config.NUM_WORKERS,
    )

    model  = MRAST(pretrained=True).to(device)
    params = model.count_params()
    logger.info(f"[Model] {params['total']/1e6:.1f}M total")

    model.freeze_backbone(freeze=True)
    criterion = MRASTLoss()

    param_groups = model.get_param_groups(Config.LR_BASE, Config.LR_BACKBONE)
    optimizer    = torch.optim.AdamW(param_groups, weight_decay=Config.WEIGHT_DECAY)
    scheduler    = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs - Config.WARMUP_EPOCHS), eta_min=1e-7)
    scaler = GradScaler("cuda", enabled=Config.USE_AMP)

    start_epoch = 1
    best_recall = 0.0
    best_icbhi  = 0.0
    no_improve  = 0
    thresholds  = [0.5] * Config.N_CLASSES
    history: List[dict] = []

    if resume and os.path.exists(resume):
        ckpt = torch.load(resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        start_epoch = ckpt.get("epoch", 1) + 1
        best_recall = ckpt.get("best_recall", 0.0)
        best_icbhi  = ckpt.get("best_icbhi",  0.0)
        logger.info(f"Resumed from epoch {start_epoch-1}, best_recall={best_recall:.4f}")
        if start_epoch > Config.WARMUP_EPOCHS:
            model.freeze_backbone(freeze=False)

    logger.info("🚀Train begins")

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()

        if epoch <= Config.WARMUP_EPOCHS:
            lr = Config.LR_WARMUP + (Config.LR_BASE - Config.LR_WARMUP) * epoch / Config.WARMUP_EPOCHS
            set_lr(optimizer, lr)
        else:
            if epoch == Config.WARMUP_EPOCHS + 1:
                model.freeze_backbone(freeze=False)
                logger.info("[Model] Backbone dégelé")
            scheduler.step()

        train_m = train_epoch(model, train_loader, criterion, optimizer,
                              scaler, device, epoch, logger)

        if torch.isnan(torch.tensor(train_m["total"])):
            logger.error(f"NaN à epoch {epoch}. Skip.")
            continue

        val_m = evaluate(model, val_loader, device, thresholds=thresholds)

        logger.info(
            f"[Epoch {epoch:03d}/{epochs}] "
            f"Loss={train_m['total']:.4f} | "
            f"Train-Recall={train_m['macro_recall']:.4f} | "
            f"Val-Recall={val_m['macro_recall']:.4f} | "
            f"Val-ICBHI={val_m['icbhi_score']:.4f} | "
            f"LR={optimizer.param_groups[0]['lr']:.2e} | "
            f"t={time.time()-t0:.0f}s"
        )

        improved = False
        if val_m["macro_recall"] > best_recall:
            best_recall = val_m["macro_recall"]
            save_checkpoint(
                {"model_state": model.state_dict(), "epoch": epoch,
                 "best_recall": best_recall, "best_icbhi": best_icbhi},
                os.path.join(output_dir, "best_recall.pth"),
            )
            logger.info(f"  ✓ Best recall: {best_recall:.4f} — saved")
            improved = True; no_improve = 0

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
            logger.info(f"  💾 Checkpoint E{epoch}")

        history.append({"epoch": epoch, "train_loss": train_m["total"],
                         "train_recall": train_m["macro_recall"],
                         "val_recall": val_m["macro_recall"],
                         "val_icbhi": val_m["icbhi_score"]})
        save_json(history, os.path.join(output_dir, "history.json"))

        if no_improve >= Config.EARLY_STOP_PATIENCE:
            logger.info(f"[EarlyStop] {no_improve} epochs sans amélioration")
            break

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
