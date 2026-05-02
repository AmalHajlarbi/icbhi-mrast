"""
eval.py — Évaluation BiLSTM ICBHI
Modification : get_predictions passe mel ET mfcc au modèle.
"""

import os
import json
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.amp import autocast
from torch.utils.data import DataLoader
from sklearn.metrics import (
    recall_score, f1_score, accuracy_score,
    confusion_matrix, fbeta_score,
)

from config import Config


@torch.no_grad()
def get_predictions(
    model:      nn.Module,
    loader:     DataLoader,
    device:     torch.device,
    thresholds: Optional[List[float]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_probs:  List[np.ndarray] = []
    all_labels: List[int]        = []

    for feats, labels in loader:
        mel  = feats["mel"].to(device)
        # Passe mfcc si disponible dans le batch
        mfcc = feats["mfcc"].to(device) if "mfcc" in feats else None

        with autocast("cuda", enabled=Config.USE_AMP):
            logits, _ = model(mel, mfcc)

        probs = torch.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)
        all_labels.extend(labels.numpy().tolist())

    all_probs  = np.vstack(all_probs)
    all_labels = np.array(all_labels, dtype=int)

    if thresholds is not None:
        shifted   = all_probs - np.array(thresholds).reshape(1, -1)
        all_preds = np.argmax(shifted, axis=1)
    else:
        all_preds = np.argmax(all_probs, axis=1)

    return all_probs, all_preds, all_labels


def compute_icbhi_metrics(preds: np.ndarray, labels: np.ndarray) -> Dict:
    macro_recall     = recall_score(labels, preds, average="macro", zero_division=0)
    per_class_recall = recall_score(labels, preds, average=None, zero_division=0)
    specificity      = float(per_class_recall[0]) if len(per_class_recall) > 0 else 0.0
    icbhi            = (macro_recall + specificity) / 2.0
    macro_f1         = f1_score(labels, preds, average="macro", zero_division=0)
    accuracy         = accuracy_score(labels, preds)
    cm               = confusion_matrix(labels, preds, labels=list(range(Config.N_CLASSES)))

    f2_per_class = {}
    for c, cls_name in enumerate(Config.CLASSES):
        bin_labels = (labels == c).astype(int)
        bin_preds  = (preds  == c).astype(int)
        f2_per_class[cls_name] = float(
            fbeta_score(bin_labels, bin_preds, beta=2.0, zero_division=0)
        )

    return {
        "macro_recall":     float(macro_recall),
        "specificity":      float(specificity),
        "icbhi_score":      float(icbhi),
        "macro_f1":         float(macro_f1),
        "accuracy":         float(accuracy),
        "recall_per_class": {
            Config.CLASSES[i]: float(per_class_recall[i])
            for i in range(min(len(per_class_recall), Config.N_CLASSES))
        },
        "f2_per_class":     f2_per_class,
        "confusion_matrix": cm.tolist(),
        "n_samples":        int(len(labels)),
    }


def evaluate(
    model:      nn.Module,
    loader:     DataLoader,
    device:     torch.device,
    thresholds: Optional[List[float]] = None,
) -> Dict:
    _, preds, labels = get_predictions(model, loader, device, thresholds)
    return compute_icbhi_metrics(preds, labels)


def optimize_thresholds(
    model:  nn.Module,
    loader: DataLoader,
    device: torch.device,
    beta:   float = Config.THRESHOLD_BETA,
    n_grid: int   = 80,
) -> List[float]:
    """
    Grid search seuils — beta différencié par classe :
      Normal  : F1 (beta=1.0) — ne pas sacrifier la Specificity
      Crackle : F2 (beta=2.0)
      Wheeze  : F2 (beta=2.0)
      Both    : F2 (beta=2.0) — recall prioritaire sur les classes rares
    """
    probs, _, labels = get_predictions(model, loader, device, thresholds=None)
    best_thresholds  = [0.5] * Config.N_CLASSES
    per_class_beta   = [1.0, 2.0, 2.0, 2.0]

    for c in range(Config.N_CLASSES):
        best_f = 0.0
        bin_labels = (labels == c).astype(int)
        c_beta     = per_class_beta[c]

        for t in np.linspace(0.05, 0.95, n_grid):
            candidate = list(best_thresholds)
            candidate[c] = t
            shifted   = probs - np.array(candidate).reshape(1, -1)
            cur_preds = np.argmax(shifted, axis=1)
            bin_preds = (cur_preds == c).astype(int)
            f = fbeta_score(bin_labels, bin_preds, beta=c_beta, zero_division=0)
            if f > best_f:
                best_f = f
                best_thresholds[c] = t

    # Plancher bas sur Both et Wheeze pour forcer le recall
    best_thresholds[2] = min(best_thresholds[2], 0.35)  # Wheeze
    best_thresholds[3] = min(best_thresholds[3], 0.30)  # Both

    return best_thresholds


def print_metrics(metrics: Dict, title: str = "Evaluation Results") -> None:
    sep = "=" * 60
    print(f"\n{sep}")
    print(f"  {title}")
    print(sep)
    print(f"  Sensitivity (Macro Recall) : {metrics['macro_recall']*100:.2f}%")
    print(f"  Specificity (Normal Recall): {metrics['specificity']*100:.2f}%")
    print(f"  ICBHI Score                : {metrics['icbhi_score']*100:.2f}%")
    print(f"  Macro F1                   : {metrics['macro_f1']*100:.2f}%")
    print(f"  Accuracy                   : {metrics['accuracy']*100:.2f}%")
    print(f"  Samples                    : {metrics['n_samples']}")
    print(f"\n  Recall per class:")
    for cls, rec in metrics["recall_per_class"].items():
        bar = "█" * int(rec * 20)
        print(f"    {cls:<10} : {rec*100:.2f}%  {bar}")
    print(f"\n  F2-score per class (beta=2):")
    for cls, f2 in metrics["f2_per_class"].items():
        print(f"    {cls:<10} : {f2*100:.2f}%")
    print(f"\n  Confusion Matrix (rows=true, cols=pred):")
    print(f"  {'':10}", end="")
    for c in Config.CLASSES:
        print(f"  {c[:6]:>6}", end="")
    print()
    cm = np.array(metrics["confusion_matrix"])
    for i, row_name in enumerate(Config.CLASSES):
        print(f"  {row_name:<10}", end="")
        row_sum = cm[i].sum()
        for val in cm[i]:
            pct = val / max(row_sum, 1) * 100
            print(f"  {pct:>5.1f}%", end="")
        print(f"  (n={row_sum})")
    print(sep + "\n")


def save_report(metrics: Dict, thresholds: List[float], output_dir: str) -> None:
    report = {
        "metrics":    metrics,
        "thresholds": dict(zip(Config.CLASSES, thresholds)),
    }
    path = os.path.join(output_dir, "evaluation_report.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Report saved → {path}")
