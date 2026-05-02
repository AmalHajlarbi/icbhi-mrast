"""
loss.py — LSTMLoss : Focal + SoftRecall + ASL
Objectif : Macro Recall > 60%

STRATÉGIE LOSS :
  Focal Loss (50%) : pénalise les exemples mal classés, ignore les faciles
    → force le modèle à apprendre les classes difficiles (Both, Wheeze)
  SoftRecall (30%) : gradient direct sur le recall par classe
    → signal explicite "tu rates trop Both"
  ASL (20%) : downweight les négatifs faciles
    → évite que Normal écrase les pathologies rares

Label Smoothing intégré dans Focal : évite la sur-confiance (overfitting)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple

from config import Config


# ─── 1. Focal Loss avec Label Smoothing ──────────────────────────────────────

class FocalLossWithSmoothing(nn.Module):
    """
    Focal Loss (Lin et al., 2017) + Label Smoothing.
    Poids par classe inversement proportionnels à la fréquence.

    Le Label Smoothing (ε=0.1) remplace :
      y=1 → y=0.9
      y=0 → y=0.1/3 ≈ 0.033
    → Empêche le modèle d'être trop confiant → réduit overfitting.

    Les poids classe sont calculés depuis CLASS_FREQ pour compenser le déséquilibre
    MÊME après oversampling (l'oversampling ne corrige pas la difficulté intrinseque).
    """

    def __init__(
        self,
        gamma:          float = Config.FOCAL_GAMMA,
        label_smoothing: float = Config.LABEL_SMOOTHING,
        class_freq:     list  = Config.CLASS_FREQ,
    ):
        super().__init__()
        self.gamma           = gamma
        self.label_smoothing = label_smoothing

        # Poids inverse-fréquence normalisés
        inv_freq = [1.0 / f for f in class_freq]
        s        = sum(inv_freq)
        weights  = [w * len(inv_freq) / s for w in inv_freq]
        self.register_buffer("class_weights",
                             torch.tensor(weights, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits  : (B, C)
        targets : (B,)
        """
        C  = logits.size(1)
        w  = self.class_weights.to(logits.device)

        # CE avec label smoothing + poids classe
        ce = F.cross_entropy(
            logits, targets,
            weight=w,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )

        # Modulation focale : (1-pt)^gamma
        pt = torch.exp(-ce)
        focal = ((1.0 - pt) ** self.gamma) * ce

        return focal.mean()


# ─── 2. SoftRecall Loss ───────────────────────────────────────────────────────

class SoftRecallLoss(nn.Module):
    """
    Gradient direct sur le recall de chaque classe.
    Poids inversement proportionnels à la fréquence :
      Normal  (53%) : 0.5  — déjà bien représenté
      Crackle (27%) : 1.0
      Wheeze  (13%) : 2.5  — difficile, boost fort
      Both     (7%) : 4.0  — très rare, boost maximum
    """

    def __init__(
        self,
        class_weights: Tuple[float, ...] = (0.5, 1.0, 2.5, 4.0),
        eps:           float             = 1e-8,
    ):
        super().__init__()
        self.eps = eps
        self.register_buffer("cw", torch.tensor(class_weights, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        C     = logits.size(1)
        probs = torch.softmax(logits, dim=1)        # (B, C)
        oh    = F.one_hot(targets, C).float()       # (B, C)

        soft_tp     = (probs * oh).sum(dim=0)       # (C,)
        n_pos       = oh.sum(dim=0)                 # (C,)
        soft_recall = soft_tp / (n_pos + self.eps)  # (C,)
        present     = (n_pos > 0).float()           # (C,)

        cw          = self.cw.to(logits.device)
        loss_per_c  = cw * (1.0 - soft_recall) * present

        n_present   = present.sum().clamp(min=1.0)
        return loss_per_c.sum() / n_present


# ─── 3. Asymmetric Loss légère ────────────────────────────────────────────────

class AsymmetricLoss(nn.Module):
    """ASL (Ridnik et al., ICCV 2021) — version allégée."""

    def __init__(
        self,
        gamma_neg: float = Config.GAMMA_NEG,
        gamma_pos: float = Config.GAMMA_POS,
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


# ─── 4. LSTMLoss — combinaison finale ────────────────────────────────────────

class LSTMLoss(nn.Module):
    """
    L = w_focal * Focal + w_recall * SoftRecall + w_asl * ASL

    Focal (50%)     : apprentissage des exemples difficiles
    SoftRecall (30%): boost recall classes rares (Both, Wheeze)
    ASL (20%)       : éviter que Normal écrase les minorités
    """

    def __init__(
        self,
        w_focal:  float = Config.W_FOCAL,
        w_recall: float = Config.W_SOFT_RECALL,
        w_asl:    float = Config.W_ASL,
    ):
        super().__init__()
        total = w_focal + w_recall + w_asl
        self.w_focal  = w_focal  / total
        self.w_recall = w_recall / total
        self.w_asl    = w_asl    / total

        self.focal    = FocalLossWithSmoothing()
        self.soft_r   = SoftRecallLoss()
        self.asl      = AsymmetricLoss()

    def forward(
        self,
        logits:    torch.Tensor,   # (B, C)
        proto_sim: torch.Tensor,   # (B, T, K) — ignoré, maintenu pour compatibilité
        targets:   torch.Tensor,   # (B,)
    ) -> Tuple[torch.Tensor, Dict[str, float]]:

        lf = self.focal(logits, targets)
        lr = self.soft_r(logits, targets)
        la = self.asl(logits, targets)

        total = self.w_focal * lf + self.w_recall * lr + self.w_asl * la

        return total, {
            "total":       total.item(),
            "focal":       lf.item(),
            "soft_recall": lr.item(),
            "asl":         la.item(),
        }


# Alias pour compatibilité avec train.py existant
MRASTLoss = LSTMLoss
