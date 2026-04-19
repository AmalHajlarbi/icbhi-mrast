"""
loss.py — Fonctions de perte orientées recall + gestion du déséquilibre

Changement principal vs version initiale :
  RecallBoostLoss remplace MRASTLoss comme wrapper.
  Ajoute une pénalité explicite sur les faux négatifs par classe minoritaire
  via un terme de recall supervisé différentiable (soft recall loss).

Composantes :
  1. AsymmetricLoss (ASL)          : γ⁺=0, γ⁻=6 → down-weight négatifs faciles
  2. ClassBalancedFocalLoss (CBFL) : poids CB + focal focusing
  3. PrototypeLoss                 : regularisation espace prototypes PAG
  4. SoftRecallLoss      [NOUVEAU] : pénalise directement les faux négatifs
  5. RecallBoostLoss               : combinaison des 4 composantes
"""

import math
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


# ─── 1. Asymmetric Loss ───────────────────────────────────────────────────────

class AsymmetricLoss(nn.Module):
    """
    ASL (Ridnik et al., ICCV 2021) — γ⁻=6 pour downweight encore plus agressif.
    """

    def __init__(
        self,
        gamma_neg: float = Config.GAMMA_NEG,   # 6 dans la config optimisée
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
        targets_oh = F.one_hot(targets, C).float()

        probs     = torch.sigmoid(logits)
        probs_neg = torch.clamp(probs - self.clip, min=0)

        log_pos = targets_oh     * torch.log(probs       + self.eps)
        log_neg = (1 - targets_oh) * torch.log(1 - probs_neg + self.eps)

        pt_pos = probs
        pt_neg = probs_neg

        loss = -(
            targets_oh       * (1 - pt_pos) ** self.gamma_pos * log_pos +
            (1 - targets_oh) * pt_neg       ** self.gamma_neg * log_neg
        )
        return loss.mean()


# ─── 2. Class-Balanced Focal Loss ─────────────────────────────────────────────

class ClassBalancedFocalLoss(nn.Module):
    """CB-Loss (Cui et al., CVPR 2019) + Focal."""

    def __init__(
        self,
        class_freq: list  = Config.CLASS_FREQ,
        n_total:    int   = 6898,
        beta:       float = 0.9999,
        gamma:      float = Config.FOCAL_GAMMA,
    ):
        super().__init__()
        self.gamma = gamma
        n_k = [f * n_total for f in class_freq]
        cb_weights = [(1.0 - beta) / (1.0 - beta ** n) for n in n_k]
        total_w    = sum(cb_weights)
        cb_weights = [w * len(cb_weights) / total_w for w in cb_weights]
        self.register_buffer("weights", torch.tensor(cb_weights, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        w  = self.weights.to(logits.device)
        ce = F.cross_entropy(logits, targets, weight=w, reduction="none")
        pt = torch.exp(-ce)
        return ((1.0 - pt) ** self.gamma * ce).mean()


# ─── 3. Prototype Contrastive Loss ────────────────────────────────────────────

class PrototypeLoss(nn.Module):
    """Force les features PAG à rester proches des prototypes de classe."""

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, proto_sim: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        sim_avg = proto_sim.mean(dim=1)   # (B, K)
        return F.cross_entropy(sim_avg / self.temperature, targets)


# ─── 4. Soft Recall Loss [NOUVEAU] ────────────────────────────────────────────

class SoftRecallLoss(nn.Module):
    """
    Pénalise directement les faux négatifs de manière différentiable.

    Principe :
      Pour chaque classe c, on calcule un recall "soft" basé sur les probabilités :
        soft_TP_c = somme des probs[c] pour les vrais positifs de c
        soft_FN_c = somme des (1 - probs[c]) pour les vrais positifs de c
        soft_recall_c = soft_TP_c / (soft_TP_c + soft_FN_c + eps)
      Loss = somme pondérée de (1 - soft_recall_c) sur les classes minoritaires.

    Avantage : gradient direct sur le recall → le modèle est pénalisé
    explicitement pour avoir un faible recall sur Crackle, Wheeze, Both.

    Poids des classes (inverse de la fréquence, normalisé) :
      Normal  (53%) : poids 0.5   → moins pénalisé
      Crackle (27%) : poids 1.0
      Wheeze  (13%) : poids 2.0
      Both     (7%) : poids 3.0
    """

    def __init__(
        self,
        class_weights: Tuple[float, ...] = (0.5, 1.0, 2.0, 3.0),
        eps: float = 1e-8,
    ):
        super().__init__()
        self.eps = eps
        self.register_buffer(
            "class_weights",
            torch.tensor(class_weights, dtype=torch.float32)
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits  : (B, C)
        targets : (B,)
        """
        probs      = torch.softmax(logits, dim=1)   # (B, C)
        targets_oh = F.one_hot(targets, logits.size(1)).float()   # (B, C)

        total_loss = torch.tensor(0.0, device=logits.device, requires_grad=True)

        for c in range(logits.size(1)):
            mask = targets_oh[:, c]                 # (B,) — 1 si vrai positif de c
            n_pos = mask.sum()
            if n_pos == 0:
                continue

            prob_c   = probs[:, c]                  # (B,)
            soft_tp  = (mask * prob_c).sum()
            soft_fn  = (mask * (1.0 - prob_c)).sum()
            recall_c = soft_tp / (soft_tp + soft_fn + self.eps)

            w = self.class_weights[c]
            total_loss = total_loss + w * (1.0 - recall_c)

        return total_loss / logits.size(1)


# ─── 5. RecallBoostLoss — combinaison finale ─────────────────────────────────

class RecallBoostLoss(nn.Module):
    """
    Loss totale optimisée pour le recall :

    L = w_asl·L_ASL + w_cbfl·L_CBFL + w_proto·L_proto + w_recall·L_SoftRecall

    Rationale :
      - L_ASL      (50%) : composante principale orientée recall
      - L_CBFL     (20%) : gestion du déséquilibre via poids CB
      - L_proto    (10%) : structuration de l'espace latent PAG
      - L_SoftRecall(20%): pénalise DIRECTEMENT les faux négatifs [NOUVEAU]

    Note : les poids W_ASL/W_CBFL/W_PROTO de Config sont utilisés,
    et W_RECALL = 1 - W_ASL - W_CBFL - W_PROTO pour sommer à 1.
    """

    def __init__(
        self,
        w_asl:    float = Config.W_ASL,
        w_cbfl:   float = Config.W_CBFL,
        w_proto:  float = Config.W_PROTO,
        w_recall: float = 0.20,              # poids SoftRecallLoss
    ):
        super().__init__()

        # Renormaliser pour que la somme = 1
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
        logits:    torch.Tensor,    # (B, C)
        proto_sim: torch.Tensor,    # (B, T, K)
        targets:   torch.Tensor,    # (B,)
    ) -> Tuple[torch.Tensor, Dict[str, float]]:

        l_asl    = self.asl(logits, targets)
        l_cbfl   = self.cbfl(logits, targets)
        l_proto  = self.proto(proto_sim, targets)
        l_recall = self.soft_r(logits, targets)

        total = (
            self.w_asl    * l_asl   +
            self.w_cbfl   * l_cbfl  +
            self.w_proto  * l_proto +
            self.w_recall * l_recall
        )

        breakdown = {
            "total":       total.item(),
            "asl":         l_asl.item(),
            "cbfl":        l_cbfl.item(),
            "proto":       l_proto.item(),
            "soft_recall": l_recall.item(),
        }
        return total, breakdown


# ─── Alias backward-compatible (train.py importe MRASTLoss) ──────────────────
# train.py fait : from loss import MRASTLoss
# On redirige vers RecallBoostLoss sans modifier train.py
MRASTLoss = RecallBoostLoss
