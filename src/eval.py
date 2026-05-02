"""
eval.py v5 — Optimisation des seuils directement sur macro_recall

MODIFICATIONS v5 :
  [K] optimize_thresholds optimise maintenant macro_recall directement
      (au lieu de F2-score par classe)
      Raison : F2 optimise un compromise recall/precision par classe en silo.
      Optimiser macro_recall directement donne des seuils mieux alignés
      avec la métrique finale mesurée au test.
  Reste inchangé : get_predictions, compute_icbhi_metrics, print_metrics, save_report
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


# --- Inférence batch ---------------------------------------------------------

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

        with autocast("cuda", enabled=Config.USE_AMP):
            logits, _ = model(mel)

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


# --- Calcul métriques ICBHI --------------------------------------------------

def compute_icbhi_metrics(
    preds:  np.ndarray,
    labels: np.ndarray,
) -> Dict:
    macro_recall = recall_score(labels, preds, average="macro", zero_division=0)

    per_class_recall = recall_score(labels, preds, average=None, zero_division=0)
    specificity = float(per_class_recall[0]) if len(per_class_recall) > 0 else 0.0

    icbhi = (macro_recall + specificity) / 2.0

    macro_f1 = f1_score(labels, preds, average="macro",    zero_division=0)
    accuracy = accuracy_score(labels, preds)
    cm       = confusion_matrix(labels, preds, labels=list(range(Config.N_CLASSES)))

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


# --- Fonction principale d'évaluation ----------------------------------------

def evaluate(
    model:      nn.Module,
    loader:     DataLoader,
    device:     torch.device,
    thresholds: Optional[List[float]] = None,
) -> Dict:
    _, preds, labels = get_predictions(model, loader, device, thresholds)
    return compute_icbhi_metrics(preds, labels)


# --- Optimisation des seuils de décision -------------------------------------

def optimize_thresholds(
    model:  nn.Module,
    loader: DataLoader,
    device: torch.device,
    beta:   float = Config.THRESHOLD_BETA,
    n_grid: int   = 80,
) -> List[float]:
    """
    [MODIF K] Grid search sur les seuils pour maximiser le MACRO RECALL global.

    Avant (v4) : optimisait F2-score PAR CLASSE de façon indépendante.
    Problème : F2 optimise un compromis recall/precision par classe en silo,
    ce qui peut améliorer le recall d'une classe au détriment des autres.
    Le résultat final en macro recall était sous-optimal.

    Après (v5) : optimise la macro_recall GLOBALE.
    Pour chaque classe c, on cherche le seuil t qui maximise la macro_recall
    en gardant les autres seuils fixes.
    Aligné directement avec la métrique finale.

    Note : on garde beta=1.5 comme fallback mais la métrique principale est recall.
    Retourne : list de seuils [Normal, Crackle, Wheeze, Both]
    """
    probs, _, labels = get_predictions(model, loader, device, thresholds=None)
    best_thresholds  = [0.5] * Config.N_CLASSES

    for c in range(Config.N_CLASSES):
        best_macro_recall = 0.0

        for t in np.linspace(0.05, 0.95, n_grid):
            candidate = list(best_thresholds)
            candidate[c] = t
            shifted      = probs - np.array(candidate).reshape(1, -1)
            cur_preds    = np.argmax(shifted, axis=1)
            # [MODIF K] Optimiser macro_recall directement (pas F2 par classe)
            macro_r = recall_score(labels, cur_preds, average="macro", zero_division=0)
            if macro_r > best_macro_recall:
                best_macro_recall = macro_r
                best_thresholds[c] = t

    return best_thresholds


# --- Affichage des métriques -------------------------------------------------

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
        print(f"    {cls:<10} : {rec*100:.2f}%")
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


# --- Sauvegarde rapport complet ----------------------------------------------

def save_report(metrics: Dict, thresholds: List[float], output_dir: str) -> None:
    report = {
        "metrics":    metrics,
        "thresholds": dict(zip(Config.CLASSES, thresholds)),
    }
    path = os.path.join(output_dir, "evaluation_report.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Report saved -> {path}")


# --- Script standalone -------------------------------------------------------

if __name__ == "__main__":
    import argparse
    from dataset import get_dataloaders
    from model import MRAST
    from utils import set_seed, load_json

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",  required=True)
    parser.add_argument("--data_dir",    default=Config.DATA_DIR)
    parser.add_argument("--split_file",  default=Config.SPLIT_FILE)
    parser.add_argument("--thresholds",  default=None)
    parser.add_argument("--output_dir",  default=Config.OUTPUT_DIR)
    args = parser.parse_args()

    set_seed(Config.SEED)
    device = torch.device(Config.DEVICE)

    _, _, test_loader = get_dataloaders(
        data_dir=args.data_dir, split_file=args.split_file,
        batch_size=Config.BATCH_SIZE, num_workers=Config.NUM_WORKERS,
    )

    model = MRAST(pretrained=False).to(device)
    ckpt  = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])

    thresholds = [0.5] * Config.N_CLASSES
    if args.thresholds and os.path.exists(args.thresholds):
        thresholds = load_json(args.thresholds)["thresholds"]

    metrics = evaluate(model, test_loader, device, thresholds=thresholds)
    print_metrics(metrics, title="Test Set Results")
    save_report(metrics, thresholds, args.output_dir)
