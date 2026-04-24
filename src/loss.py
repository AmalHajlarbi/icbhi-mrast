"""
loss.py — RecallBoostLoss v2 : correction du biais vers Crackle/Wheeze

Problème identifié dans les logs :
  - Normal  → prédit Crackle 49% du temps
  - Both    → prédit Wheeze  65% du temps
  → Oversampling trop agressif + class_weights SoftRecall déséquilibrés

Corrections :
  1. Label smoothing = 0.10 dans CBFL → réduit la sur-confiance
  2. SoftRecallLoss : class_weights (1.0,1.5,2.0,2.5) vs (0.5,1.0,2.0,3.0)
     → gradient plus homogène, Normal reçoit plus de signal
  3. GAMMA_NEG = 4 (vs 6) → moins agressif, plus stable
  4. PrototypeLoss supprimée (instable sur petit val set)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple

from config import Config


# ─── 1. Asymmetric Loss ───────────────────────────────────────────────────────

class AsymmetricLoss(nn.Module):
    """ASL — GAMMA_NEG=4 (réduit vs v1=6, plus stable)."""

    def __init__(
        self,
        gamma_neg: float = Config.GAMMA_NEG,
        gamma_pos: float = 0.0,
        clip:      float = 0.05,
        eps:       float = 1e-8,
    ):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip      = clip
        self.eps       = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        B, C = logits.shape
        oh   = F.one_hot(targets, C).float()
        p    = torch.sigmoid(logits)
        pn   = torch.clamp(p - self.clip, min=0)
        lp   = oh       * torch.log(p  + self.eps)
        ln   = (1 - oh) * torch.log(1 - pn + self.eps)
        loss = -(
            oh       * (1 - p)  ** self.gamma_pos * lp +
            (1 - oh) * pn       ** self.gamma_neg * ln
        )
        return loss.mean()


# ─── 2. Class-Balanced Focal Loss avec Label Smoothing ───────────────────────

class ClassBalancedFocalLoss(nn.Module):
    """
    CB-Loss + Focal + Label Smoothing (0.10).
    Label smoothing réduit la sur-confiance → moins d'overfitting.
    """

    def __init__(
        self,
        class_freq:      list  = Config.CLASS_FREQ,
        n_total:         int   = 6898,
        beta:            float = 0.9999,
        gamma:           float = Config.FOCAL_GAMMA,
        label_smoothing: float = Config.LABEL_SMOOTHING,
    ):
        super().__init__()
        self.gamma           = gamma
        self.label_smoothing = label_smoothing
        n_k = [f * n_total for f in class_freq]
        cb  = [(1.0 - beta) / (1.0 - beta ** n) for n in n_k]
        s   = sum(cb)
        cb  = [w * len(cb) / s for w in cb]
        self.register_buffer("weights", torch.tensor(cb, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        w  = self.weights.to(logits.device)
        ce = F.cross_entropy(
            logits, targets,
            weight=w,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        pt = torch.exp(-ce)
        return ((1.0 - pt) ** self.gamma * ce).mean()


# ─── 3. Soft Recall Loss vectorisée v2 ───────────────────────────────────────

class SoftRecallLoss(nn.Module):
    """
    Pénalise les faux négatifs différentiablement — 100% vectorisée.

    Poids v2 : (1.0, 1.5, 2.0, 2.5)
      Normal reçoit plus de gradient qu'en v1 (0.5)
      → recall Normal remonte, biais Crackle réduit
    """

    def __init__(
        self,
        class_weights: Tuple[float, ...] = (1.0, 1.5, 2.0, 2.5),
        eps: float = 1e-8,
    ):
        super().__init__()
        self.eps = eps
        self.register_buffer(
            "cw", torch.tensor(class_weights, dtype=torch.float32)
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        C           = logits.size(1)
        probs       = torch.softmax(logits, dim=1)
        oh          = F.one_hot(targets, C).float()
        soft_tp     = (probs * oh).sum(dim=0)
        n_pos       = oh.sum(dim=0)
        soft_recall = soft_tp / (n_pos + self.eps)
        present     = (n_pos > 0).float()
        cw          = self.cw.to(logits.device)
        loss_per_c  = cw * (1.0 - soft_recall) * present
        n_present   = present.sum().clamp(min=1.0)
        return loss_per_c.sum() / n_present


# ─── 4. RecallBoostLoss v2 ────────────────────────────────────────────────────

class RecallBoostLoss(nn.Module):
    """
    L = w_asl·ASL + w_cbfl·CBFL + w_recall·SoftRecall
    PrototypeLoss désactivée (w_proto=0) — instable sur petit val set.
    """

    def __init__(
        self,
        w_asl:    float = Config.W_ASL,
        w_cbfl:   float = Config.W_CBFL,
        w_proto:  float = 0.0,
        w_recall: float = 0.20,
    ):
        super().__init__()
        total         = w_asl + w_cbfl + w_recall
        self.w_asl    = w_asl    / total
        self.w_cbfl   = w_cbfl   / total
        self.w_recall = w_recall / total
        self.asl      = AsymmetricLoss()
        self.cbfl     = ClassBalancedFocalLoss()
        self.soft_r   = SoftRecallLoss()

    def forward(
        self,
        logits:    torch.Tensor,
        proto_sim: torch.Tensor,   # ignoré
        targets:   torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        la    = self.asl(logits, targets)
        lc    = self.cbfl(logits, targets)
        lr    = self.soft_r(logits, targets)
        total = self.w_asl * la + self.w_cbfl * lc + self.w_recall * lr
        return total, {
            "total":       total.item(),
            "asl":         la.item(),
            "cbfl":        lc.item(),
            "proto":       0.0,
            "soft_recall": lr.item(),
        }


# Alias backward-compatible
MRASTLoss = RecallBoostLoss
