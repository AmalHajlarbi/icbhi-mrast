"""
model.py v6 — MelProjector + AST + classifier avec DropPath

Corrections anti-overfitting :
  - DROPOUT 0.50 sur le classifier (était 0.35)
  - DropPath (stochastic depth) entre les couches FC
  - BatchNorm supprimé du classifier (cause overfitting sur petits datasets)
  - Projection Mel → tokens simplifiée (moins de params à mémoriser)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

from config import Config


# ─── DropPath (Stochastic Depth) ─────────────────────────────────────────────

class DropPath(nn.Module):
    """
    Stochastic Depth (Huang et al., 2016).
    Drop aléatoire de chemins entiers pendant le train.
    Plus efficace que Dropout seul pour les réseaux profonds.
    """
    def __init__(self, drop_prob: float = 0.1):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask  = torch.rand(shape, device=x.device) < keep
        return x * mask / keep


# ─── Projection MEL → tokens ─────────────────────────────────────────────────

class MelProjector(nn.Module):
    """
    (B, 1, F, T) → (B, T', D_MODEL)
    CNN léger : 3 blocs seulement, moins de params à mémoriser.
    """
    def __init__(self, n_mels: int = Config.N_MELS, d_model: int = Config.D_MODEL):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, (3, 3), stride=(2, 1), padding=(1, 1), bias=False),
            nn.BatchNorm2d(32), nn.GELU(),

            nn.Conv2d(32, 64, (3, 3), stride=(2, 1), padding=(1, 1), bias=False),
            nn.BatchNorm2d(64), nn.GELU(),

            nn.Conv2d(64, 128, (3, 3), stride=(2, 1), padding=(1, 1), bias=False),
            nn.BatchNorm2d(128), nn.GELU(),

            nn.AdaptiveAvgPool2d((1, None)),
        )
        self.proj = nn.Linear(128, d_model)
        self.norm = nn.LayerNorm(d_model)
        # Dropout sur la projection : empêche la dépendance à des tokens spécifiques
        self.drop = nn.Dropout(p=0.1)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        h = self.cnn(mel).squeeze(2)        # (B, 128, T)
        h = h.permute(0, 2, 1)             # (B, T, 128)
        return self.drop(self.norm(self.proj(h)))


# ─── AST loader ───────────────────────────────────────────────────────────────

def _try_load_ast(name: str) -> Tuple[nn.Module, bool]:
    try:
        from transformers import ASTModel
        print(f"[Model] Loading pretrained AST: {name}")
        return ASTModel.from_pretrained(name), True
    except Exception as e:
        print(f"[Model] AST unavailable ({e}). Using LightTransformer.")
        return None, False


class LightTransformerEncoder(nn.Module):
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
        self.pos_embed = nn.Parameter(torch.zeros(1, 520, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        B, T, D = x.shape
        cls = self.cls_token.expand(B, -1, -1)
        x   = torch.cat([cls, x], dim=1)
        x   = x + self.pos_embed[:, :T + 1, :]
        out = self.encoder(x)
        class _Out:
            def __init__(self, h): self.last_hidden_state = h
        return _Out(out)


# ─── Modèle principal ─────────────────────────────────────────────────────────

class MRAST(nn.Module):

    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.projector = MelProjector()

        ast_model, ast_ok = _try_load_ast(Config.AST_PRETRAINED) if pretrained else (None, False)
        if ast_ok:
            self.backbone  = ast_model.encoder
            self.use_ast   = True
            self.cls_token = nn.Parameter(torch.zeros(1, 1, Config.D_MODEL))
            self.pos_embed = nn.Parameter(torch.zeros(1, 520, Config.D_MODEL))
            self.ast_norm  = nn.LayerNorm(Config.D_MODEL)
            nn.init.trunc_normal_(self.cls_token, std=0.02)
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        else:
            self.backbone = LightTransformerEncoder()
            self.use_ast  = False
            self.ast_norm = nn.Identity()

        d = Config.DROPOUT  # 0.50

        # CORRECTION : DropPath entre les couches FC
        # + pas de BatchNorm1d (cause overfitting sur petit dataset)
        self.classifier = nn.Sequential(
            nn.LayerNorm(Config.D_MODEL),
            nn.Linear(Config.D_MODEL, 512),
            nn.GELU(),
            nn.Dropout(d),
            DropPath(0.10),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(d),
            DropPath(0.10),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(d * 0.5),
            nn.Linear(128, Config.N_CLASSES),
        )
        self._init_weights()

    def _init_weights(self):
        for m in [self.projector, self.classifier]:
            for p in m.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)

    def freeze_backbone(self, freeze: bool = True):
        if self.use_ast:
            for p in self.backbone.parameters():
                p.requires_grad = not freeze
            print(f"[Model] Backbone {'gelé' if freeze else 'dégelé'}")

    def unfreeze_top_n(self, n: int):
        """Dégèle les n dernières couches du backbone AST, gèle le reste."""
        if not self.use_ast:
            self.freeze_backbone(freeze=False)
            return
        # Geler tout d'abord
        for p in self.backbone.parameters():
            p.requires_grad = False
        # Puis dégeler les n dernières couches
        layers = list(self.backbone.layer)
        n_total = len(layers)
        for layer in layers[max(0, n_total - n):]:
            for p in layer.parameters():
                p.requires_grad = True
        print(f"[Model] {min(n, n_total)}/{n_total} couches backbone dégelées")

    def _run_backbone(self, x):
        B, T, D = x.shape
        if self.use_ast:
            cls = self.cls_token.expand(B, -1, -1)
            x   = torch.cat([cls, x], dim=1)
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
        return self.backbone(x).last_hidden_state

    def forward(self, mel, mfcc=None, cqt=None):
        tokens = self.projector(mel)
        enc    = self._run_backbone(tokens)
        cls_out = enc[:, 0, :]
        avg_out = enc[:, 1:, :].mean(dim=1)
        pooled  = (cls_out + avg_out) / 2.0
        logits  = self.classifier(pooled)
        proto_sim = logits.unsqueeze(1).expand(-1, enc.size(1), -1)
        return logits, proto_sim

    def get_param_groups(self, lr_base: float, lr_backbone: float):
        backbone_params = list(self.backbone.parameters()) if self.use_ast else []
        backbone_ids    = {id(p) for p in backbone_params}
        other_params    = [p for p in self.parameters() if id(p) not in backbone_ids]
        return [
            {"params": backbone_params, "lr": lr_backbone,
             "weight_decay": Config.WEIGHT_DECAY_BACKBONE},  # WD fort backbone
            {"params": other_params,    "lr": lr_base,
             "weight_decay": Config.WEIGHT_DECAY},
        ]

    def count_params(self):
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}
