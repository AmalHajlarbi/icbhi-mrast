"""
loss.py — RecallBoostLoss : ASL + CBFL + PrototypeLoss + SoftRecallLoss
MRASTLoss = alias backward-compatible pour train.py

FIXES vs version précédente :
  - SoftRecallLoss : remplace la boucle for + torch.tensor(0.0) par
    une implémentation 100% vectorisée → gradient correct, soft_recall > 0
  - RecallBoostLoss : renormalisation des poids corrigée
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple

from config import Config


# ─── 1. Asymmetric Loss ───────────────────────────────────────────────────────

class AsymmetricLoss(nn.Module):
    """
    ASL (Ridnik et al., ICCV 2021).
    γ⁻=6 : downweight agressif des négatifs faciles → recall élevé.
    """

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


# ─── 2. Class-Balanced Focal Loss ─────────────────────────────────────────────

class ClassBalancedFocalLoss(nn.Module):
    """CB-Loss (Cui et al., CVPR 2019) + Focal modulation."""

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


# ─── 3. Prototype Contrastive Loss ────────────────────────────────────────────

class PrototypeLoss(nn.Module):
    """Force les features PAG à rester proches des prototypes de classe."""

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(
        self, proto_sim: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        return F.cross_entropy(
            proto_sim.mean(dim=1) / self.temperature, targets
        )


# ─── 4. Soft Recall Loss — version vectorisée ────────────────────────────────

class SoftRecallLoss(nn.Module):
    """
    Pénalise directement les faux négatifs de manière différentiable.

    Pour chaque classe c :
        soft_recall_c = sum(p_c * mask_c) / (sum(mask_c) + eps)
        loss_c = class_weight_c * (1 - soft_recall_c)

    Implémentation 100% vectorisée (pas de boucle for, pas de torch.tensor(0.0))
    → graphe de calcul intact → gradient non nul dès le premier step.

    Poids par classe (inverse fréquence normalisé) :
        Normal  (53%) : 0.5  — moins pénalisé
        Crackle (27%) : 1.0
        Wheeze  (13%) : 2.0
        Both     (7%) : 3.0
    """

    def __init__(
        self,
        class_weights: Tuple[float, ...] = (0.5, 1.0, 2.0, 3.0),
        eps: float = 1e-8,
    ):
        super().__init__()
        self.eps = eps
        self.register_buffer(
            "cw", torch.tensor(class_weights, dtype=torch.float32)
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits  : (B, C)  — logits bruts
        targets : (B,)    — labels entiers
        Retourne un scalaire différentiable.
        """
        C     = logits.size(1)
        probs = torch.softmax(logits, dim=1)               # (B, C)
        oh    = F.one_hot(targets, C).float()              # (B, C)

        # soft_tp[c] = somme des probs[c] pour les vrais positifs de c
        # Vectorisé : (B, C).T @ (B, C) diag → (C,)
        soft_tp  = (probs * oh).sum(dim=0)                 # (C,)
        n_pos    = oh.sum(dim=0)                           # (C,) — nb vrais pos

        # soft_recall[c] = soft_tp[c] / n_pos[c]
        # Si n_pos[c] == 0 → recall_c = 1 (pas de pénalité pour classe absente)
        soft_recall = soft_tp / (n_pos + self.eps)         # (C,)

        # Masque : ignorer les classes absentes dans le batch
        present     = (n_pos > 0).float()                  # (C,)

        # Loss pondérée : somme sur les classes présentes
        cw          = self.cw.to(logits.device)
        loss_per_c  = cw * (1.0 - soft_recall) * present  # (C,)

        # Normaliser par le nombre de classes présentes (évite division par 0)
        n_present   = present.sum().clamp(min=1.0)
        return loss_per_c.sum() / n_present


# ─── 5. RecallBoostLoss — combinaison finale ──────────────────────────────────

class RecallBoostLoss(nn.Module):
    """
    L = w_asl·L_ASL + w_cbfl·L_CBFL + w_proto·L_proto + w_recall·L_SoftRecall

    Poids par défaut (après renormalisation) :
        ASL        : 0.60 / 1.20 = 50%
        CBFL       : 0.25 / 1.20 = 21%
        Proto      : 0.15 / 1.20 = 12%
        SoftRecall : 0.20 / 1.20 = 17%
    """

    def __init__(
        self,
        w_asl:    float = Config.W_ASL,    # 0.60
        w_cbfl:   float = Config.W_CBFL,   # 0.25
        w_proto:  float = Config.W_PROTO,  # 0.15
        w_recall: float = 0.20,
    ):
        super().__init__()
        total = w_asl + w_cbfl + w_proto + w_recall
        self.w_asl    = w_asl    / total
        self.w_cbfl   = w_cbfl   / total
        self.w_proto  = w_proto  / total
        self.w_recall = w_recall / total

        self.asl    = AsymmetricLoss()
        self.cbfl   = ClassBalancedFocalLoss()
        self.proto  = PrototypeLoss()
        self.soft_r = SoftRecallLoss()

    def forward(
        self,
        logits:    torch.Tensor,   # (B, C)
        proto_sim: torch.Tensor,   # (B, T, K)
        targets:   torch.Tensor,   # (B,)
    ) -> Tuple[torch.Tensor, Dict[str, float]]:

        la = self.asl(logits, targets)
        lc = self.cbfl(logits, targets)
        lp = self.proto(proto_sim, targets)
        lr = self.soft_r(logits, targets)

        total = (
            self.w_asl    * la +
            self.w_cbfl   * lc +
            self.w_proto  * lp +
            self.w_recall * lr
        )

        return total, {
            "total":       total.item(),
            "asl":         la.item(),
            "cbfl":        lc.item(),
            "proto":       lp.item(),
            "soft_recall": lr.item(),   # ← doit être > 0 dès l'epoch 1
        }


# ─── Alias backward-compatible ────────────────────────────────────────────────
# train.py fait : from loss import MRASTLoss
MRASTLoss = RecallBoostLoss


