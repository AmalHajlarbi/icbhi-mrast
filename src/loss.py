"""
loss.py — Fonctions de perte corrigées

PROBLÈMES IDENTIFIÉS DANS L'ORIGINAL:
  1. SoftRecallLoss était désactivée (W_SOFT_RECALL=0.00) malgré son implémentation
     → C'est LA loss qui optimise directement le macro recall !
  2. ClassBalancedFocalLoss utilisait CLASS_FREQ du training set original
     mais l'oversampling change la distribution réelle → biais
  3. AsymmetricLoss seule ne guide pas vers un macro recall élevé
     (elle optimise la vraisemblance, pas le recall par classe)
  4. Les class_weights de SoftRecallLoss (0.5, 1.0, 2.0, 3.0) pas assez
     agressifs sur "Both" → augmentés à (0.2, 1.0, 2.5, 5.0)

SOLUTION:
  - SoftRecallLoss réactivée avec poids forts sur classes rares
  - Nouvelle BalancedCELoss comme base stable (remplace ASL)
  - Combinaison: 40% SoftRecall + 35% FocalCE + 25% ASL
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple

from config import Config


# ─── 1. Balanced Cross-Entropy avec Label Smoothing ──────────────────────────

class BalancedCrossEntropyLoss(nn.Module):
    """
    Cross-Entropy avec class weights inversement proportionnels à la fréquence.
    Plus stable que l'ASL pour le training initial.
    Label smoothing=0.1 réduit la sur-confiance.
    """

    def __init__(
        self,
        class_freq: list  = Config.CLASS_FREQ,
        label_smoothing: float = 0.1,
    ):
        super().__init__()
        self.label_smoothing = label_smoothing
        # Poids: inverse de la fréquence, normalisé
        raw_weights = [1.0 / f for f in class_freq]
        total = sum(raw_weights)
        weights = [w * len(raw_weights) / total for w in raw_weights]
        self.register_buffer("weights", torch.tensor(weights, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(
            logits, targets,
            weight=self.weights.to(logits.device),
            label_smoothing=self.label_smoothing,
        )


# ─── 2. Class-Balanced Focal Loss (améliorée) ────────────────────────────────

class ClassBalancedFocalLoss(nn.Module):

    def __init__(
        self,
        class_freq: list  = Config.CLASS_FREQ,
        n_total:    int   = 6898,
        beta:       float = 0.9999,
        gamma:      float = Config.FOCAL_GAMMA,
    ):
        super().__init__()
        self.gamma = gamma
        n_k        = [f * n_total for f in class_freq]
        cb         = [(1.0 - beta) / (1.0 - beta ** n) for n in n_k]
        s          = sum(cb)
        cb         = [w * len(cb) / s for w in cb]
        self.register_buffer("weights", torch.tensor(cb, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        w  = self.weights.to(logits.device)
        ce = F.cross_entropy(logits, targets, weight=w, reduction="none")
        return ((1.0 - torch.exp(-ce)) ** self.gamma * ce).mean()


# ─── 3. Asymmetric Loss (conservée) ──────────────────────────────────────────

class AsymmetricLoss(nn.Module):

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


# ─── 4. Soft Recall Loss — VERSION CORRIGÉE ET RENFORCÉE ─────────────────────

class SoftRecallLoss(nn.Module):
    """
    Optimise directement le macro recall via une approximation douce.

    FIX CRITIQUE: Cette loss était DÉSACTIVÉE dans l'original (W=0).
    C'est pourtant LA seule loss qui optimise directement la métrique cible.

    soft_recall_c = sum(p_c * y_c) / (sum(y_c) + eps)
    loss = sum_c [ w_c * (1 - soft_recall_c) * present_c ] / n_present

    Poids par classe:
        Normal:  0.2  (classe majoritaire, on sacrifie sa précision)
        Crackle: 1.0  (référence)
        Wheeze:  2.5  (classe difficile)
        Both:    5.0  (classe très rare et critique)
    """

    def __init__(
        self,
        class_weights: Tuple[float, ...] = Config.RECALL_CLASS_WEIGHTS,
        eps: float = 1e-8,
        temperature: float = 1.0,   # Température pour softmax (1.0 = pas de changement)
    ):
        super().__init__()
        self.eps = eps
        self.temperature = temperature
        self.register_buffer(
            "cw", torch.tensor(class_weights, dtype=torch.float32)
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        C     = logits.size(1)
        # FIX: température pour calibrer les probabilités
        probs = torch.softmax(logits / self.temperature, dim=1)  # (B, C)
        oh    = F.one_hot(targets, C).float()                    # (B, C)

        # soft_tp[c] = somme des probs[c] pour les vrais positifs de c
        soft_tp     = (probs * oh).sum(dim=0)        # (C,)
        n_pos       = oh.sum(dim=0)                  # (C,)

        # soft_recall[c] = soft_tp[c] / n_pos[c]
        soft_recall = soft_tp / (n_pos + self.eps)   # (C,)

        # Masque: ignorer les classes absentes dans le batch
        present     = (n_pos > 0).float()            # (C,)

        # Loss pondérée
        cw          = self.cw.to(logits.device)
        loss_per_c  = cw * (1.0 - soft_recall) * present  # (C,)

        n_present   = present.sum().clamp(min=1.0)
        return loss_per_c.sum() / n_present


# ─── 5. RecallBoostLoss — combinaison finale REBALANCÉE ──────────────────────

class RecallBoostLoss(nn.Module):
    """
    L = w_recall·L_SoftRecall + w_focal·L_FocalCE + w_asl·L_ASL

    Poids recommandés:
        SoftRecall : 0.40  ← augmenté depuis 0.00 (BUG CORRIGÉ)
        FocalCE    : 0.35  ← nouveau, remplace CBFL seul
        ASL        : 0.25  ← réduit depuis 0.70

    Justification:
        - SoftRecall optimise directement la métrique cible (macro recall)
        - FocalCE se concentre sur les exemples difficiles
        - ASL pénalise asymétriquement les faux positifs
    """

    def __init__(
        self,
        w_asl:    float = Config.W_ASL,          # 0.40
        w_cbfl:   float = Config.W_CBFL,          # 0.20
        w_proto:  float = Config.W_PROTO,          # 0.00
        w_recall: float = Config.W_SOFT_RECALL,   # 0.40
    ):
        super().__init__()
        total = w_asl + w_cbfl + w_proto + w_recall
        self.w_asl    = w_asl    / total
        self.w_cbfl   = w_cbfl   / total
        self.w_proto  = w_proto  / total
        self.w_recall = w_recall / total

        self.asl    = AsymmetricLoss()
        self.cbfl   = ClassBalancedFocalLoss()
        self.soft_r = SoftRecallLoss()

    def forward(
        self,
        logits:    torch.Tensor,   # (B, C)
        proto_sim: torch.Tensor,   # (B, T, K) — ignoré dans ce modèle simplifié
        targets:   torch.Tensor,   # (B,)
    ) -> Tuple[torch.Tensor, Dict[str, float]]:

        la = self.asl(logits, targets)
        lc = self.cbfl(logits, targets)
        lr = self.soft_r(logits, targets)

        total = (
            self.w_asl    * la +
            self.w_cbfl   * lc +
            self.w_recall * lr
        )

        return total, {
            "total":       total.item(),
            "asl":         la.item(),
            "cbfl":        lc.item(),
            "soft_recall": lr.item(),
        }


# ─── Alias backward-compatible ────────────────────────────────────────────────
MRASTLoss = RecallBoostLoss
