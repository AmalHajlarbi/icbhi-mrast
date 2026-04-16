"""
loss.py — Fonctions de perte orientées recall + gestion du déséquilibre
 
Composantes :
  1. AsymmetricLoss (ASL)       : γ⁺=0, γ⁻=4 → down-weight négatifs faciles
  2. ClassBalancedFocalLoss     : poids CB + focal focusing
  3. PrototypeLoss              : regularisation espace prototypes PAG
  4. MRASTLoss                  : combinaison pondérée des 3 composantes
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
    ASL (Ridnik et al., ICCV 2021).
    Traite différemment positifs et négatifs :
      - γ⁺ = 0     → pas de downweighting des vrais positifs (maximise recall)
      - γ⁻ = 4     → downweighting agressif des négatifs faciles
      - clip = 0.05 → seuil pour ignorer les négatifs très confiants
 
    Avantage vs Focal Loss : la Focal Loss traite symmétriquement pos/neg.
    ASL asymétrique force le modèle à corriger les faux négatifs en priorité.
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
        """
        logits  : (B, C)  — logits bruts (pas de softmax)
        targets : (B,)    — indices de classe
        """
        # One-hot encoding
        B, C = logits.shape
        targets_oh = F.one_hot(targets, C).float()   # (B, C)
 
        # Probabilités sigmoid (traitement multi-label compatible)
        probs      = torch.sigmoid(logits)
        probs_neg  = torch.clamp(probs - self.clip, min=0)   # décalage négatifs
 
        # Log-probabilités positives et négatives
        log_pos = targets_oh     * torch.log(probs       + self.eps)
        log_neg = (1 - targets_oh) * torch.log(1 - probs_neg + self.eps)
 
        # Facteurs asymétriques de modulation
        pt_pos = probs
        pt_neg = probs_neg
 
        loss = -(
            targets_oh     * (1 - pt_pos) ** self.gamma_pos * log_pos +
            (1 - targets_oh) * pt_neg     ** self.gamma_neg * log_neg
        )
        return loss.mean()
 
 
# ─── 2. Class-Balanced Focal Loss ─────────────────────────────────────────────
 
class ClassBalancedFocalLoss(nn.Module):
    """
    CB-Loss (Cui et al., CVPR 2019) + Focal modulation.
    Poids effectifs : w_k = (1 - β) / (1 - β^n_k)
    avec β = (N-1)/N et n_k = nombre d'exemples de la classe k.
 
    Combiné avec Focal Loss (γ=2) pour réduire la contribution des exemples faciles.
    """
 
    def __init__(
        self,
        class_freq:   list = Config.CLASS_FREQ,
        n_total:      int  = 6898,          # cycles ICBHI total
        beta:         float = 0.9999,
        gamma:        float = Config.FOCAL_GAMMA,
    ):
        super().__init__()
        self.gamma = gamma
 
        # Nombre effectif par classe
        n_k = [f * n_total for f in class_freq]
 
        # Poids Class-Balanced
        cb_weights = [(1.0 - beta) / (1.0 - beta ** n) for n in n_k]
        total_w    = sum(cb_weights)
        cb_weights = [w * len(cb_weights) / total_w for w in cb_weights]
 
        self.register_buffer(
            "weights",
            torch.tensor(cb_weights, dtype=torch.float32)
        )
 
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits  : (B, C)
        targets : (B,)
        """
        w  = self.weights.to(logits.device)
        ce = F.cross_entropy(logits, targets, weight=w, reduction="none")
        pt = torch.exp(-ce)
        focal_loss = ((1.0 - pt) ** self.gamma) * ce
        return focal_loss.mean()
 
 
# ─── 3. Prototype Contrastive Loss ────────────────────────────────────────────
 
class PrototypeLoss(nn.Module):
    """
    Force les features PAG à être proches des prototypes de classe.
    Modèle la similarité cosinus comme un problème de classification
    dans l'espace prototype normalisé.
 
    Justification : maintient un espace latent structuré où chaque classe
    occupe une région compacte et distincte → moins de faux négatifs.
    """
 
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
 
    def forward(
        self,
        proto_sim: torch.Tensor,    # (B, T, K)  — sortie PAGAttention
        targets:   torch.Tensor,    # (B,)
    ) -> torch.Tensor:
        # Moyenne temporelle → (B, K)
        sim_avg = proto_sim.mean(dim=1)
        # Cross-entropy dans l'espace prototype
        return F.cross_entropy(sim_avg / self.temperature, targets)
 
 
# ─── 4. Loss composite MR-AST ────────────────────────────────────────────────
 
class MRASTLoss(nn.Module):
    """
    Loss totale : L = w_asl·L_ASL + w_cbfl·L_CBFL + w_proto·L_proto
 
    Rationale des poids :
      - L_ASL  (50%) : composante principale orientée recall
      - L_CBFL (30%) : gestion du déséquilibre via poids CB
      - L_proto (20%) : structuration de l'espace latent PAG
    """
 
    def __init__(
        self,
        w_asl:   float = Config.W_ASL,
        w_cbfl:  float = Config.W_CBFL,
        w_proto: float = Config.W_PROTO,
    ):
        super().__init__()
        self.w_asl   = w_asl
        self.w_cbfl  = w_cbfl
        self.w_proto = w_proto
 
        self.asl   = AsymmetricLoss()
        self.cbfl  = ClassBalancedFocalLoss()
        self.proto = PrototypeLoss()
 
    def forward(
        self,
        logits:    torch.Tensor,    # (B, C)
        proto_sim: torch.Tensor,    # (B, T, K)
        targets:   torch.Tensor,    # (B,)
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        l_asl   = self.asl(logits, targets)
        l_cbfl  = self.cbfl(logits, targets)
        l_proto = self.proto(proto_sim, targets)
 
        total = (self.w_asl   * l_asl   +
                 self.w_cbfl  * l_cbfl  +
                 self.w_proto * l_proto)
 
        breakdown = {
            "total": total.item(),
            "asl":   l_asl.item(),
            "cbfl":  l_cbfl.item(),
            "proto": l_proto.item(),
        }
        return total, breakdown
 
