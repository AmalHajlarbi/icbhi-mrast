"""
loss.py — MRASTLoss stable : ASL + CBFL
SoftRecallLoss conservée dans le code mais désactivée (W_RECALL=0 dans config).
Elle peut être réactivée progressivement une fois la baseline stable.

Leçon apprise : la SoftRecallLoss avec class_weights déséquilibrés
pousse le modèle à ignorer Normal → recall Normal = 1.3%.
Ne la réactiver que si Normal recall > 40% en baseline.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple

from config import Config


# ─── 1. Asymmetric Loss ───────────────────────────────────────────────────────

class AsymmetricLoss(nn.Module):
    """ASL (Ridnik et al., ICCV 2021) — composante principale."""

    def __init__(
        self,
        gamma_neg: float = Config.GAMMA_NEG,   # 4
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
    """CB-Loss (Cui et al., CVPR 2019) + Focal — sans label smoothing."""

    def __init__(
        self,
        class_freq: list  = Config.CLASS_FREQ,
        n_total:    int   = 6898,
        beta:       float = 0.9999,
        gamma:      float = Config.FOCAL_GAMMA,
    ):
        super().__init__()
        self.gamma = gamma
        n_k  = [f * n_total for f in class_freq]
        cb   = [(1.0 - beta) / (1.0 - beta ** n) for n in n_k]
        s    = sum(cb)
        cb   = [w * len(cb) / s for w in cb]
        self.register_buffer("weights", torch.tensor(cb, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        w  = self.weights.to(logits.device)
        ce = F.cross_entropy(logits, targets, weight=w, reduction="none")
        pt = torch.exp(-ce)
        return ((1.0 - pt) ** self.gamma * ce).mean()


# ─── 3. PrototypeLoss — désactivée mais conservée pour compatibilité ──────────

class PrototypeLoss(nn.Module):
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, proto_sim: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(
            proto_sim.mean(dim=1) / self.temperature, targets
        )


# ─── 4. SoftRecallLoss — conservée, désactivée via W_RECALL=0 ────────────────

class SoftRecallLoss(nn.Module):
    """
    Désactivée par défaut (Config.W_RECALL = 0.0).
    À réactiver seulement quand Normal recall > 40% en baseline.
    class_weights équilibrés : (1.0, 1.2, 1.5, 2.0) — progression douce.
    """

    def __init__(
        self,
        class_weights: Tuple[float, ...] = (1.0, 1.2, 1.5, 2.0),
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


# ─── 5. MRASTLoss — combinaison finale ───────────────────────────────────────

class MRASTLoss(nn.Module):
    """
    L = w_asl·ASL + w_cbfl·CBFL  (+ w_proto·Proto + w_recall·SoftRecall si activés)

    Config actuelle (W_RECALL=0, W_PROTO=0) :
        ASL  : 0.60 / 1.00 = 60%
        CBFL : 0.40 / 1.00 = 40%
    """

    def __init__(
        self,
        w_asl:    float = Config.W_ASL,    # 0.60
        w_cbfl:   float = Config.W_CBFL,   # 0.40
        w_proto:  float = Config.W_PROTO,  # 0.00
        w_recall: float = Config.W_RECALL, # 0.00
    ):
        super().__init__()
        total = w_asl + w_cbfl + max(w_proto, 0) + max(w_recall, 0)
        total = max(total, 1e-8)

        self.w_asl    = w_asl    / total
        self.w_cbfl   = w_cbfl   / total
        self.w_proto  = w_proto  / total
        self.w_recall = w_recall / total

        self.asl    = AsymmetricLoss()
        self.cbfl   = ClassBalancedFocalLoss()
        self.proto  = PrototypeLoss()       if w_proto  > 0 else None
        self.soft_r = SoftRecallLoss()      if w_recall > 0 else None

    def forward(
        self,
        logits:    torch.Tensor,   # (B, C)
        proto_sim: torch.Tensor,   # (B, T, K)
        targets:   torch.Tensor,   # (B,)
    ) -> Tuple[torch.Tensor, Dict[str, float]]:

        la = self.asl(logits, targets)
        lc = self.cbfl(logits, targets)
        lp = self.proto(proto_sim, targets) if self.proto  is not None else torch.tensor(0.0)
        lr = self.soft_r(logits, targets)   if self.soft_r is not None else torch.tensor(0.0)

        total = self.w_asl * la + self.w_cbfl * lc

        if self.proto  is not None:
            total = total + self.w_proto  * lp
        if self.soft_r is not None:
            total = total + self.w_recall * lr

        return total, {
            "total":       total.item(),
            "asl":         la.item(),
            "cbfl":        lc.item(),
            "proto":       lp.item() if isinstance(lp, torch.Tensor) else 0.0,
            "soft_recall": lr.item() if isinstance(lr, torch.Tensor) else 0.0,
        }


# Alias backward-compatible
RecallBoostLoss = MRASTLoss
