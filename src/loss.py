"""
loss.py v2 — Loss simplifiée : ASL(70%) + CBFL(30%)
CORRECTIONS v2 :
  - SoftRecall SUPPRIMÉE (valeur=0.0 dans logs = bug gradient)
  - PrototypeLoss DÉSACTIVÉE (simplification)
"""

from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import Config


class AsymmetricLoss(nn.Module):
    """ASL : gamma_pos=0 (no TP downweight) + gamma_neg=4 (ignore easy negatives)."""

    def __init__(self, gamma_neg=Config.GAMMA_NEG, gamma_pos=Config.GAMMA_POS,
                 clip=0.05, eps=1e-8):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip      = clip
        self.eps       = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        B, C       = logits.shape
        targets_oh = F.one_hot(targets, C).float()
        probs      = torch.sigmoid(logits)
        probs_neg  = torch.clamp(probs - self.clip, min=0)

        log_pos = targets_oh       * torch.log(probs       + self.eps)
        log_neg = (1 - targets_oh) * torch.log(1 - probs_neg + self.eps)

        loss = -(
            targets_oh       * (1 - probs)  ** self.gamma_pos * log_pos +
            (1 - targets_oh) * probs_neg    ** self.gamma_neg * log_neg
        )
        return loss.mean()


class ClassBalancedFocalLoss(nn.Module):
    """CB-Loss + Focal : poids inversement proportionnels à la fréquence de classe."""

    def __init__(self, class_freq=Config.CLASS_FREQ, n_total=6898,
                 beta=0.9999, gamma=Config.FOCAL_GAMMA):
        super().__init__()
        self.gamma = gamma
        n_k        = [f * n_total for f in class_freq]
        cb_w       = [(1 - beta) / (1 - beta**n) for n in n_k]
        total_w    = sum(cb_w)
        cb_w       = [w * len(cb_w) / total_w for w in cb_w]
        self.register_buffer("weights", torch.tensor(cb_w, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        w          = self.weights.to(logits.device)
        ce         = F.cross_entropy(logits, targets, weight=w, reduction="none")
        pt         = torch.exp(-ce)
        return (((1 - pt) ** self.gamma) * ce).mean()


class MRASTLoss(nn.Module):
    """
    Loss totale v2 : 0.70 * ASL + 0.30 * CBFL
    proto_sim accepté en signature pour compatibilité mais ignoré.
    """

    def __init__(self, w_asl=Config.W_ASL, w_cbfl=Config.W_CBFL):
        super().__init__()
        self.w_asl  = w_asl
        self.w_cbfl = w_cbfl
        self.asl    = AsymmetricLoss()
        self.cbfl   = ClassBalancedFocalLoss()

    def forward(self, logits: torch.Tensor, proto_sim: torch.Tensor,
                targets: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        l_asl  = self.asl(logits, targets)
        l_cbfl = self.cbfl(logits, targets)
        total  = self.w_asl * l_asl + self.w_cbfl * l_cbfl
        return total, {
            "total": total.item(), "asl": l_asl.item(),
            "cbfl": l_cbfl.item(), "proto": 0.0, "soft_recall": 0.0,
        }
