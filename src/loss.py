"""
loss.py v5 — RecallBoostLoss avec SoftRecallLoss réactivée + Label Smoothing

MODIFICATIONS v5 :
  [F] SoftRecallLoss réactivée (W_SOFT_RECALL=0.30 dans config.py)
      => gradient direct sur le recall de chaque classe
  [H] Label Smoothing 0.10 dans ClassBalancedFocalLoss
      => réduit la confiance excessive sur la classe Normal (majoritaire)
  [F2] Poids SoftRecallLoss augmentés pour "Both" : (0.5, 1.0, 2.0, 4.0)
       => Both passe de weight=3.0 à 4.0 pour compenser son rare recall (20%)

INCHANGÉ :
  - AsymmetricLoss (ASL) : robuste, reste tel quel
  - PrototypeLoss : W_PROTO=0.00 (toujours désactivé, instable)
  - RecallBoostLoss : alias MRASTLoss conservé pour compatibilité train.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple

from config import Config


# --- 1. Asymmetric Loss ------------------------------------------------------

class AsymmetricLoss(nn.Module):
    """
    ASL (Ridnik et al., ICCV 2021).
    gamma_neg=4 (réduit de 5->4) : downweight des négatifs faciles.
    gamma_pos=0 : ne pas pénaliser les vrais positifs.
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


# --- 2. Class-Balanced Focal Loss avec Label Smoothing -----------------------

class ClassBalancedFocalLoss(nn.Module):
    """
    CB-Loss (Cui et al., CVPR 2019) + Focal modulation.

    [MODIF H] Label Smoothing 0.10 ajouté :
    Au lieu de cibler one-hot hard labels, on utilise des soft labels :
        y_smooth = (1 - ls) * y_onehot + ls / C
    Cela empêche le modèle d'être sur-confiant sur Normal (53% des données)
    et l'oblige à maintenir une distribution plus diffuse => moins d'overfitting.
    """

    def __init__(
        self,
        class_freq:     list  = Config.CLASS_FREQ,
        n_total:        int   = 6898,
        beta:           float = 0.9999,
        gamma:          float = Config.FOCAL_GAMMA,
        label_smoothing: float = Config.LABEL_SMOOTHING,  # [MODIF H]
    ):
        super().__init__()
        self.gamma          = gamma
        self.label_smoothing = label_smoothing
        n_k  = [f * n_total for f in class_freq]
        cb   = [(1.0 - beta) / (1.0 - beta ** n) for n in n_k]
        s    = sum(cb)
        cb   = [w * len(cb) / s for w in cb]
        self.register_buffer("weights", torch.tensor(cb, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        w  = self.weights.to(logits.device)

        if self.label_smoothing > 0:
            # Label smoothing : soft cross-entropy
            C       = logits.size(1)
            oh      = F.one_hot(targets, C).float()
            smooth  = self.label_smoothing / C
            y_soft  = oh * (1 - self.label_smoothing) + smooth
            log_p   = F.log_softmax(logits, dim=1)
            # Appliquer class weights
            w_exp   = w[targets]                           # (B,)
            ce      = -(y_soft * log_p).sum(dim=1)         # (B,)
            ce      = ce * w_exp
        else:
            ce = F.cross_entropy(logits, targets, weight=w, reduction="none")

        return ((1.0 - torch.exp(-ce)) ** self.gamma * ce).mean()


# --- 3. Prototype Contrastive Loss -------------------------------------------

class PrototypeLoss(nn.Module):
    """Force les features à rester proches des prototypes de classe."""

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(
        self, proto_sim: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        return F.cross_entropy(
            proto_sim.mean(dim=1) / self.temperature, targets
        )


# --- 4. Soft Recall Loss — version vectorisée --------------------------------

class SoftRecallLoss(nn.Module):
    """
    Pénalise directement les faux négatifs de manière différentiable.

    [MODIF F2] Poids par classe mis à jour :
        Normal  (53%) : 0.5  — moins pénalisé (classe facile)
        Crackle (27%) : 1.0
        Wheeze  (13%) : 2.0
        Both     (7%) : 4.0  — augmenté de 3.0 à 4.0 (recall=20%, le pire)

    Raison : recall Both=20% est catastrophique. Un poids 4.0 (vs 3.0 avant)
    crée un signal de gradient plus fort pour forcer le modèle à reconnaître
    les cycles avec crackle ET wheeze simultanément.

    Implémentation 100% vectorisée (gradient correct, pas de boucle for).
    """

    def __init__(
        self,
        class_weights: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),  # [MODIF F2]
        eps: float = 1e-8,
    ):
        super().__init__()
        self.eps = eps
        self.register_buffer(
            "cw", torch.tensor(class_weights, dtype=torch.float32)
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        C     = logits.size(1)
        probs = torch.softmax(logits, dim=1)               # (B, C)
        oh    = F.one_hot(targets, C).float()              # (B, C)

        soft_tp     = (probs * oh).sum(dim=0)              # (C,)
        n_pos       = oh.sum(dim=0)                        # (C,)
        soft_recall = soft_tp / (n_pos + self.eps)         # (C,)
        present     = (n_pos > 0).float()                  # (C,)

        cw          = self.cw.to(logits.device)
        loss_per_c  = cw * (1.0 - soft_recall) * present  # (C,)
        n_present   = present.sum().clamp(min=1.0)
        return loss_per_c.sum() / n_present


# --- 5. RecallBoostLoss — combinaison finale ---------------------------------

class RecallBoostLoss(nn.Module):
    """
    L = w_asl*L_ASL + w_cbfl*L_CBFL + w_recall*L_SoftRecall

    [MODIF F] Poids rebalancés :
        Avant : ASL=0.70, CBFL=0.30, SoftRecall=0.00 (désactivée !)
        Après : ASL=0.50, CBFL=0.20, SoftRecall=0.30

    Après renormalisation (total=1.00) :
        ASL        : 50%
        CBFL       : 20%
        SoftRecall : 30%

    La SoftRecallLoss fournit un signal de gradient DIRECT sur le recall
    de chaque classe, ce qui est exactement ce que nous voulons optimiser.
    Son désactivation dans v4 (W=0.00) était une erreur majeure.
    """

    def __init__(
        self,
        w_asl:    float = Config.W_ASL,          # 0.50
        w_cbfl:   float = Config.W_CBFL,         # 0.20
        w_proto:  float = Config.W_PROTO,        # 0.00
        w_recall: float = Config.W_SOFT_RECALL,  # 0.30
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
            "soft_recall": lr.item(),
        }


# --- Alias backward-compatible -----------------------------------------------
MRASTLoss = RecallBoostLoss
