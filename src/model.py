"""
model.py — Architecture simplifiée centrée sur l'AST

PROBLÈMES IDENTIFIÉS DANS L'ORIGINAL:
  1. Triple branche (MEL+MFCC+CQT) : l'AST n'est pas conçu pour recevoir
     des MFCC ou CQT — il attend des mel-spectrogrammes.
     Les branches MFCC/CQT apportent du bruit, pas du signal.
  2. BranchCNN trop profond pour des feature maps de 128/120/84 fréquences
     → destruction d'information par les MaxPool2d(2,1) successifs
  3. PAGAttention avec température apprenante instable (peut → 0)
  4. Classifier 4 couches avec Dropout=0.45 → underfitting sévère
  5. MultiRepFusion cross-attention entre MEL et MFCC n'a pas de sens
     (espaces différents, incomparables)

SOLUTION:
  - Architecture MEL-only avec l'AST comme backbone principal
  - CNN adapté pour préparer le mel (1, 128, 501) → tokens (T, D)
  - Classifier simplifié avec Dropout réduit
  - Label smoothing intégré dans la loss (pas dans le modèle)
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


# ─── Projection MEL → tokens AST ─────────────────────────────────────────────

class MelProjector(nn.Module):
    """
    Convertit un mel-spectrogram (B, 1, F, T) en séquence de tokens (B, T', D).

    Stratégie: CNN léger pour extraire des features locales,
    puis projection linéaire vers D_MODEL.
    On évite les MaxPool agressifs qui détruisent la résolution temporelle.
    """

    def __init__(self, n_mels: int = Config.N_MELS, d_model: int = Config.D_MODEL):
        super().__init__()
        # CNN léger : 2 couches seulement, stride sur fréquence uniquement
        self.cnn = nn.Sequential(
            # (B, 1, 128, T) → (B, 32, 64, T)
            nn.Conv2d(1, 32, kernel_size=(3, 3), stride=(2, 1), padding=(1, 1), bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),

            # (B, 32, 64, T) → (B, 64, 32, T)
            nn.Conv2d(32, 64, kernel_size=(3, 3), stride=(2, 1), padding=(1, 1), bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),

            # (B, 64, 32, T) → (B, 128, 16, T)
            nn.Conv2d(64, 128, kernel_size=(3, 3), stride=(2, 1), padding=(1, 1), bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),

            # Pool sur la dimension fréquentielle seulement
            # (B, 128, 16, T) → (B, 128, 1, T)
            nn.AdaptiveAvgPool2d((1, None)),
        )
        # Projection : 128 → D_MODEL
        self.proj = nn.Linear(128, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """
        Args:
            mel: (B, 1, F, T) — mel-spectrogram
        Returns:
            tokens: (B, T, D) — séquence de tokens
        """
        h = self.cnn(mel)            # (B, 128, 1, T)
        h = h.squeeze(2)             # (B, 128, T)
        h = h.permute(0, 2, 1)      # (B, T, 128)
        return self.norm(self.proj(h))  # (B, T, D)


# ─── Chargement AST ───────────────────────────────────────────────────────────

def _try_load_ast(name: str) -> Tuple[nn.Module, bool]:
    try:
        from transformers import ASTModel
        print(f"[Model] Loading pretrained AST: {name}")
        model = ASTModel.from_pretrained(name)
        return model, True
    except Exception as e:
        print(f"[Model] AST unavailable ({e}). Using LightTransformer.")
        return None, False


class LightTransformerEncoder(nn.Module):
    """Fallback si AST indisponible."""

    def __init__(self, d_model=Config.D_MODEL, nhead=8, num_layers=4,
                 dim_ff=2048, dropout=Config.DROPOUT):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.encoder   = nn.TransformerEncoder(layer, num_layers=num_layers,
                                               enable_nested_tensor=False)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, 520, d_model))  # max T+1
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor):
        B, T, D = x.shape
        cls = self.cls_token.expand(B, -1, -1)
        x   = torch.cat([cls, x], dim=1)  # (B, T+1, D)
        x   = x + self.pos_embed[:, :T + 1, :]
        out = self.encoder(x)
        # Retourne un objet avec .last_hidden_state pour compatibilité
        class _Out:
            def __init__(self, h): self.last_hidden_state = h
        return _Out(out)


# ─── Modèle principal ─────────────────────────────────────────────────────────

class MRAST(nn.Module):
    """
    Modèle simplifié MEL-AST.

    Pipeline:
        mel (B,1,128,501)
            → MelProjector → (B, T, 768)
            → [CLS token + pos_embed]
            → AST Encoder → (B, T+1, 768)
            → CLS token → pooling
            → Classifier → (B, 4)
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()

        self.projector = MelProjector()

        ast_model, ast_ok = _try_load_ast(Config.AST_PRETRAINED) if pretrained else (None, False)
        if ast_ok:
            self.backbone  = ast_model.encoder
            self.use_ast   = True
            # Positional embedding ajustable (AST utilise 1212 patches à l'origine)
            # On créé le nôtre pour notre longueur de séquence
            self.cls_token = nn.Parameter(torch.zeros(1, 1, Config.D_MODEL))
            self.pos_embed = nn.Parameter(torch.zeros(1, 520, Config.D_MODEL))
            self.ast_norm  = nn.LayerNorm(Config.D_MODEL)
            nn.init.trunc_normal_(self.cls_token, std=0.02)
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        else:
            self.backbone = LightTransformerEncoder()
            self.use_ast  = False

        # FIX: Classifier simplifié avec Dropout réduit
        # 2 couches (au lieu de 4) suffisent quand le backbone est puissant
      """  d = Config.DROPOUT
        self.classifier = nn.Sequential(
            nn.LayerNorm(Config.D_MODEL),
            nn.Dropout(d),
            nn.Linear(Config.D_MODEL, 256),
            nn.GELU(),
            nn.Dropout(d / 2),
            nn.Linear(256, Config.N_CLASSES),
        )"""
           d = Config.DROPOUT
        self.classifier = nn.Sequential(
            nn.LayerNorm(Config.D_MODEL),
            nn.Linear(Config.D_MODEL, 512), # Augmenté pour mieux séparer les features
            nn.GELU(),
            nn.BatchNorm1d(512), # Ajout pour stabiliser le recall
            nn.Dropout(d),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(d / 2),
            nn.Linear(256, Config.N_CLASSES),
        )

        self._init_weights()

    def _init_weights(self):
        for m in [self.projector, self.classifier]:
            for p in m.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)
"""
    def freeze_backbone(self, freeze: bool = True):
        if self.use_ast:
            for p in self.backbone.parameters():
                p.requires_grad = not freeze
            status = "gelé" if freeze else "dégelé"
            print(f"[Model] Backbone {status}")
"""
    def freeze_selective(self, num_layers_to_freeze: int = 6):
        """
        Gèle les premières couches du transformateur et ne laisse 
        que les dernières (plus sémantiques) entraînables.
        """
        if self.use_ast:
            # L'encodeur AST a généralement 12 couches
            for i, layer in enumerate(self.backbone.layer):
                for p in layer.parameters():
                    p.requires_grad = (i >= num_layers_to_freeze)
            print(f"[Model] {num_layers_to_freeze} premières couches gelées définitivement")
          
    def _run_backbone(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, D) — séquence de tokens MEL
        Retourne: (B, T+1, D) avec token CLS en position 0
        """
        B, T, D = x.shape

        if self.use_ast:
            cls = self.cls_token.expand(B, -1, -1)
            x   = torch.cat([cls, x], dim=1)  # (B, T+1, D)

            # Interpoler pos_embed si nécessaire
            seq_len = x.size(1)
            if seq_len <= self.pos_embed.size(1):
                pos = self.pos_embed[:, :seq_len, :]
            else:
                pos = F.interpolate(
                    self.pos_embed.permute(0, 2, 1),
                    size=seq_len, mode="linear", align_corners=False
                ).permute(0, 2, 1)

            x   = x + pos
            out = self.backbone(x)
            return self.ast_norm(out.last_hidden_state)
        else:
            return self.backbone(x).last_hidden_state

    def forward(self, mel: torch.Tensor,
                mfcc: torch.Tensor = None,
                cqt: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            mel:  (B, 1, F, T) — mel-spectrogram (requis)
            mfcc: ignoré (gardé pour compatibilité avec l'ancien code)
            cqt:  ignoré (gardé pour compatibilité avec l'ancien code)
        Returns:
            logits:    (B, 4)
            proto_sim: (B, T, 4) — dummy pour compatibilité avec la loss
        """
        tokens  = self.projector(mel)          # (B, T, D)
        enc     = self._run_backbone(tokens)   # (B, T+1, D)

        # Pooling: CLS token + average des autres tokens
        cls_out  = enc[:, 0, :]                        # (B, D)
        avg_out  = enc[:, 1:, :].mean(dim=1)           # (B, D)
        pooled   = (cls_out + avg_out) / 2.0           # (B, D)

        logits   = self.classifier(pooled)             # (B, 4)

        # proto_sim dummy pour compatibilité avec RecallBoostLoss
        proto_sim = logits.unsqueeze(1).expand(-1, enc.size(1), -1)

        return logits, proto_sim

    def get_param_groups(self, lr_base: float, lr_backbone: float):
        backbone_params = list(self.backbone.parameters()) if self.use_ast else []
        backbone_ids    = {id(p) for p in backbone_params}
        other_params    = [p for p in self.parameters() if id(p) not in backbone_ids]
        return [
            {"params": backbone_params, "lr": lr_backbone},
            {"params": other_params,    "lr": lr_base},
        ]

    def count_params(self) -> dict:
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}
