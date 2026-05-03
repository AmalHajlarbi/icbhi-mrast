"""
loss.py v6 — Label Smoothing intégré dans CBFL

CORRECTION v6 :
  - GAMMA_NEG 5→3 : moins agressif sur les négatifs faciles
  - Label smoothing ε=0.10 dans ClassBalancedFocalLoss
    → borne la confiance max à 0.9 → réduit mémorisation
  - SoftRecall poids Both=4.0 (était 3.0) : plus de pression sur la classe rare
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple

from config import Config


class AsymmetricLoss(nn.Module):
    def __init__(self, gamma_neg=Config.GAMMA_NEG, gamma_pos=0.0,
                 clip=0.05, eps=1e-8):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip      = clip
        self.eps       = eps

    def forward(self, logits, targets):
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


class ClassBalancedFocalLoss(nn.Module):
    """
    CBFL + Label Smoothing.
    Le label smoothing transforme les targets dures en distributions douces :
      y=1 → 1-ε = 0.9
      y=0 → ε/(C-1) ≈ 0.033
    Cela empêche le modèle de pousser les logits vers ±∞ → moins d'overfitting.
    """

    def __init__(self, class_freq=Config.CLASS_FREQ, n_total=6898,
                 beta=0.9999, gamma=Config.FOCAL_GAMMA,
                 label_smoothing=Config.LABEL_SMOOTHING):
        super().__init__()
        self.gamma           = gamma
        self.label_smoothing = label_smoothing
        n_k = [f * n_total for f in class_freq]
        cb  = [(1.0 - beta) / (1.0 - beta ** n) for n in n_k]
        s   = sum(cb)
        cb  = [w * len(cb) / s for w in cb]
        self.register_buffer("weights", torch.tensor(cb, dtype=torch.float32))

    def forward(self, logits, targets):
        w  = self.weights.to(logits.device)
        # Cross-entropy avec label smoothing
        ce = F.cross_entropy(
            logits, targets,
            weight=w,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        return ((1.0 - torch.exp(-ce)) ** self.gamma * ce).mean()


class SoftRecallLoss(nn.Module):
    """
    Poids Both=4.0 (était 3.0) pour plus de pression sur la classe rare.
    """

    def __init__(self, class_weights=(0.5, 1.0, 2.0, 4.0), eps=1e-8):
        super().__init__()
        self.eps = eps
        self.register_buffer("cw", torch.tensor(class_weights, dtype=torch.float32))

    def forward(self, logits, targets):
        C     = logits.size(1)
        probs = torch.softmax(logits, dim=1)
        oh    = F.one_hot(targets, C).float()

        soft_tp     = (probs * oh).sum(dim=0)
        n_pos       = oh.sum(dim=0)
        soft_recall = soft_tp / (n_pos + self.eps)
        present     = (n_pos > 0).float()

        cw         = self.cw.to(logits.device)
        loss_per_c = cw * (1.0 - soft_recall) * present
        n_present  = present.sum().clamp(min=1.0)
        return loss_per_c.sum() / n_present


class RecallBoostLoss(nn.Module):
    """
    L = w_asl*ASL + w_cbfl*CBFL(+LabelSmoothing) + w_recall*SoftRecall
    """

    def __init__(self, w_asl=Config.W_ASL, w_cbfl=Config.W_CBFL,
                 w_proto=Config.W_PROTO, w_recall=Config.W_SOFT_RECALL):
        super().__init__()
        total = w_asl + w_cbfl + w_proto + w_recall
        self.w_asl    = w_asl    / total
        self.w_cbfl   = w_cbfl   / total
        self.w_proto  = w_proto  / total
        self.w_recall = w_recall / total

        self.asl    = AsymmetricLoss()
        self.cbfl   = ClassBalancedFocalLoss()
        self.soft_r = SoftRecallLoss()

    def forward(self, logits, proto_sim, targets):
        la = self.asl(logits, targets)
        lc = self.cbfl(logits, targets)
        lr = self.soft_r(logits, targets)

        total = self.w_asl * la + self.w_cbfl * lc + self.w_recall * lr

        return total, {
            "total":       total.item(),
            "asl":         la.item(),
            "cbfl":        lc.item(),
            "soft_recall": lr.item(),
        }


MRASTLoss = RecallBoostLoss
