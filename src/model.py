"""
model.py — Architecture CNN + BiLSTM + Attention pour ICBHI
Objectif : Macro Recall > 60% sans overfitting

POURQUOI LSTM PLUTÔT QU'AST pour ce cas :
  - ICBHI a ~6900 cycles → trop petit pour fine-tuner 86M params (AST)
  - Le cycle respiratoire est une SÉQUENCE temporelle → LSTM idéal
  - BiLSTM capture les dépendances avant/arrière (début/fin du cycle)
  - Architecture légère (~3M params) → généralise mieux sur petit dataset

ARCHITECTURE :
  Input : mel (B,1,F,T) + mfcc (B,1,M,T) — double branche CNN
      ↓
  CnnEncoder : 3 blocs Conv2D → (B, 128, T')
      ↓
  Projection : (B, T', feat_dim) séquence pour LSTM
      ↓
  BiLSTM x2  : (B, T', 2*hidden) représentation séquentielle
      ↓
  TemporalAttention : pondère les frames importantes
      ↓
  Classifier : FC → 4 classes

La double branche mel+mfcc permet de capturer à la fois :
  - Mel : texture fréquentielle (crackles = spikes hautes fréquences)
  - MFCC : enveloppe spectrale (wheezes = résonances)
"""

import math
from typing import Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


# ─── Bloc CNN léger ───────────────────────────────────────────────────────────

class CnnBlock(nn.Module):
    """Conv2D → BN → GELU → Dropout → MaxPool."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = Config.CNN_DROPOUT):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.MaxPool2d(kernel_size=(2, 1)),   # réduit fréquence, garde temps
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# ─── Encodeur CNN double branche ──────────────────────────────────────────────

class CnnEncoder(nn.Module):
    """
    Deux branches CNN indépendantes (mel + mfcc) fusionnées en séquence.
    Entrées : mel (B,1,F_mel,T) et mfcc (B,1,F_mfcc,T)
    Sortie  : (B, T, lstm_input_dim) — séquence pour le LSTM
    """

    def __init__(self):
        super().__init__()
        ch = Config.CNN_CHANNELS   # [32, 64, 128]

        # Branche Mel : (B,1,64,T) → (B,128,8,T)
        self.mel_cnn = nn.Sequential(
            CnnBlock(1,     ch[0]),   # 64 → 32 fréq
            CnnBlock(ch[0], ch[1]),   # 32 → 16 fréq
            CnnBlock(ch[1], ch[2]),   # 16 → 8 fréq
        )

        # Branche MFCC : (B,1,40,T) → (B,128,5,T)
        self.mfcc_cnn = nn.Sequential(
            CnnBlock(1,     ch[0]),   # 40 → 20 fréq
            CnnBlock(ch[0], ch[1]),   # 20 → 10 fréq
            CnnBlock(ch[1], ch[2]),   # 10 → 5 fréq
        )

        # Global average pooling sur l'axe fréquentiel
        self.mel_pool  = nn.AdaptiveAvgPool2d((1, None))   # → (B,128,1,T)
        self.mfcc_pool = nn.AdaptiveAvgPool2d((1, None))   # → (B,128,1,T)

        # Dimension de sortie pour le LSTM
        self.out_dim = ch[2] * 2 if Config.USE_MFCC else ch[2]  # 256 ou 128

    def forward(self, mel: torch.Tensor,
                mfcc: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        mel  : (B, 1, N_MELS, T)
        mfcc : (B, 1, N_MFCC, T) — optionnel
        Retourne : (B, T, out_dim) séquence temporelle
        """
        mel_f = self.mel_cnn(mel)           # (B, 128, F_mel', T)
        mel_f = self.mel_pool(mel_f)         # (B, 128, 1, T)
        mel_f = mel_f.squeeze(2)             # (B, 128, T)

        if Config.USE_MFCC and mfcc is not None:
            mfcc_f = self.mfcc_cnn(mfcc)    # (B, 128, F_mfcc', T)
            mfcc_f = self.mfcc_pool(mfcc_f) # (B, 128, 1, T)
            mfcc_f = mfcc_f.squeeze(2)      # (B, 128, T)
            feat   = torch.cat([mel_f, mfcc_f], dim=1)  # (B, 256, T)
        else:
            feat = mel_f                    # (B, 128, T)

        return feat.permute(0, 2, 1)        # (B, T, out_dim)


# ─── Attention temporelle ─────────────────────────────────────────────────────

class TemporalAttention(nn.Module):
    """
    Attention multi-têtes sur la dimension temporelle du LSTM.
    Permet au modèle de pondérer les frames importantes du cycle :
      - Début inspiration : discriminant pour Normal vs Crackle
      - Expiration : discriminant pour Wheeze
    """

    def __init__(self, d_model: int, n_heads: int = Config.ATTN_HEADS):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=0.1,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(d_model)
        # Gate appris : combine attended + original
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : (B, T, d_model) → (B, T, d_model)"""
        attended, _ = self.attn(x, x, x)    # self-attention
        gate_input  = torch.cat([x, attended], dim=-1)
        gate        = self.gate(gate_input)
        out         = gate * attended + (1 - gate) * x
        return self.norm(out)


# ─── BiLSTM principal ─────────────────────────────────────────────────────────

class BiLSTMEncoder(nn.Module):
    """
    2 couches de BiLSTM + attention temporelle.
    Le BiLSTM est adapté aux cycles respiratoires car :
      - La direction forward capture l'évolution inspiration → expiration
      - La direction backward capture le contexte post-expiration
      - La combinaison des deux donne une représentation complète du cycle
    """

    def __init__(self, input_dim: int):
        super().__init__()
        hidden = Config.LSTM_HIDDEN

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden,
            num_layers=Config.LSTM_LAYERS,
            dropout=Config.LSTM_DROPOUT if Config.LSTM_LAYERS > 1 else 0,
            bidirectional=Config.LSTM_BIDIRECT,
            batch_first=True,
        )

        # Dimension de sortie du LSTM
        self.lstm_out_dim = hidden * 2 if Config.LSTM_BIDIRECT else hidden

        # Normalisation après LSTM
        self.norm = nn.LayerNorm(self.lstm_out_dim)
        self.dropout = nn.Dropout(Config.LSTM_DROPOUT)

        # Attention temporelle (optionnelle)
        if Config.USE_ATTENTION:
            self.attention = TemporalAttention(
                d_model=self.lstm_out_dim,
                n_heads=Config.ATTN_HEADS,
            )
        else:
            self.attention = None

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x : (B, T, input_dim)
        Retourne :
          pooled   : (B, lstm_out_dim) — représentation globale (pooling)
          sequence : (B, T, lstm_out_dim) — toute la séquence
        """
        # LSTM
        out, (h_n, _) = self.lstm(x)     # (B, T, 2*hidden)
        out = self.norm(out)
        out = self.dropout(out)

        # Attention temporelle
        if self.attention is not None:
            out = self.attention(out)     # (B, T, 2*hidden)

        # Pooling : combinaison mean + max pour robustesse
        pooled_mean = out.mean(dim=1)    # (B, 2*hidden)
        pooled_max  = out.max(dim=1).values  # (B, 2*hidden)
        pooled      = (pooled_mean + pooled_max) / 2.0

        return pooled, out


# ─── Modèle complet ───────────────────────────────────────────────────────────

class LSTMClassifier(nn.Module):
    """
    Architecture complète : CnnEncoder → BiLSTM → Attention → Classifier
    ~3M paramètres (vs 86M pour AST) → adapté à ICBHI (~6900 cycles)
    """

    def __init__(self):
        super().__init__()

        # 1. Encodeur CNN
        self.cnn_encoder = CnnEncoder()
        cnn_out_dim = self.cnn_encoder.out_dim   # 256 (mel+mfcc) ou 128

        # 2. BiLSTM
        self.lstm_encoder = BiLSTMEncoder(input_dim=cnn_out_dim)
        lstm_out_dim = self.lstm_encoder.lstm_out_dim   # 512

        # 3. Classifier avec régularisation forte
        d = Config.DROPOUT
        self.classifier = nn.Sequential(
            nn.LayerNorm(lstm_out_dim),
            nn.Linear(lstm_out_dim, Config.CLASSIFIER_HIDDEN),
            nn.GELU(),
            nn.Dropout(d),
            nn.Linear(Config.CLASSIFIER_HIDDEN, Config.CLASSIFIER_HIDDEN // 2),
            nn.GELU(),
            nn.Dropout(d / 2),
            nn.Linear(Config.CLASSIFIER_HIDDEN // 2, Config.N_CLASSES),
        )

        # 4. Prototype PAG simplifié (pour compatibilité avec la loss)
        # Maintenu pour garder l'interface (logits, proto_sim)
        self.prototypes = nn.Parameter(
            torch.randn(Config.N_CLASSES, lstm_out_dim) * 0.01
        )

        self._init_weights()

    def _init_weights(self):
        for name, p in self.named_parameters():
            if 'lstm' in name:
                if 'weight_ih' in name:
                    nn.init.xavier_uniform_(p)
                elif 'weight_hh' in name:
                    nn.init.orthogonal_(p)    # init orthogonale pour LSTM
                elif 'bias' in name:
                    nn.init.zeros_(p)
                    # Forget gate bias = 1 : meilleure rétention mémoire initiale
                    n = p.size(0)
                    p.data[n//4:n//2].fill_(1.0)
            elif p.dim() > 1 and 'lstm' not in name:
                nn.init.xavier_uniform_(p)

    def forward(self, mel: torch.Tensor,
                mfcc: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        mel  : (B, 1, N_MELS, T)
        mfcc : (B, 1, N_MFCC, T) — optionnel
        Retourne : (logits, proto_sim)
          logits    : (B, 4)
          proto_sim : (B, T, 4) — similarité aux prototypes (pour PrototypeLoss)
        """
        # 1. Extraction features CNN → séquence
        seq = self.cnn_encoder(mel, mfcc)     # (B, T, cnn_out_dim)

        # 2. BiLSTM + attention → pooling
        pooled, sequence = self.lstm_encoder(seq)   # (B, lstm_out_dim), (B,T,lstm_out_dim)

        # 3. Classification
        logits = self.classifier(pooled)      # (B, 4)

        # 4. Similarité aux prototypes (pour la loss)
        # Normaliser les embeddings et les prototypes
        seq_norm   = F.normalize(sequence, dim=-1)       # (B, T, D)
        proto_norm = F.normalize(self.prototypes, dim=-1) # (4, D)
        # Similarité cosinus : (B, T, 4)
        proto_sim  = torch.einsum('btd,kd->btk', seq_norm, proto_norm)

        return logits, proto_sim

    def count_params(self) -> dict:
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}

    def get_param_groups(self, lr_base: float, lr_backbone: float = None):
        """Tous les params au même LR (pas de backbone pré-entraîné)."""
        return [{"params": self.parameters(), "lr": lr_base}]
