"""
model.py v5 — Architecture AST avec dropout réduit

MODIFICATIONS v5 :
  [B] Dropout 0.35 (au lieu de 0.50) dans le classifier
      => moins d'activations utiles masquées pour les classes rares
  Reste inchangé : MelProjector, LightTransformerEncoder, pooling, backbone
"""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import Config


# --- Projection MEL -> tokens AST -------------------------------------------

class MelProjector(nn.Module):
    """Convertit un mel-spectrogram (B, 1, F, T) en séquence de tokens (B, T', D)."""

    def __init__(self, n_mels: int = Config.N_MELS, d_model: int = Config.D_MODEL):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(3, 3), stride=(2, 1), padding=(1, 1), bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=(3, 3), stride=(2, 1), padding=(1, 1), bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=(3, 3), stride=(2, 1), padding=(1, 1), bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, None)),
        )
        self.proj = nn.Linear(128, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        h = self.cnn(mel)
        h = h.squeeze(2)
        h = h.permute(0, 2, 1)
        return self.norm(self.proj(h))


# --- Chargement AST ----------------------------------------------------------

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
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers,
                                               enable_nested_tensor=False)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, 520, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor):
        B, T, D = x.shape
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos_embed[:, :T + 1, :]
        out = self.encoder(x)
        class _Out:
            def __init__(self, h): self.last_hidden_state = h
        return _Out(out)


# --- Modèle principal --------------------------------------------------------

class MRAST(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.projector = MelProjector()

        ast_model, ast_ok = _try_load_ast(Config.AST_PRETRAINED) if pretrained else (None, False)
        if ast_ok:
            self.backbone = ast_model.encoder
            self.use_ast = True
            self.cls_token = nn.Parameter(torch.zeros(1, 1, Config.D_MODEL))
            self.pos_embed = nn.Parameter(torch.zeros(1, 520, Config.D_MODEL))
            self.ast_norm = nn.LayerNorm(Config.D_MODEL)
            nn.init.trunc_normal_(self.cls_token, std=0.02)
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        else:
            self.backbone = LightTransformerEncoder()
            self.use_ast = False

        # [MODIF B] Dropout 0.35 au lieu de 0.50
        # Un dropout trop fort (0.50) masquait trop d'activations utiles,
        # notamment celles des classes rares (Both, Wheeze) qui ont peu d'exemples.
        # 0.35 maintient une régularisation efficace sans bloquer la convergence.
        d = Config.DROPOUT  # 0.35 (v5)
        self.classifier = nn.Sequential(
            nn.LayerNorm(Config.D_MODEL),
            nn.Linear(Config.D_MODEL, 512),
            nn.GELU(),
            nn.BatchNorm1d(512),
            nn.Dropout(d),           # 0.35 (était 0.50)
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(d / 2),       # 0.175 (était 0.25)
            nn.Linear(256, Config.N_CLASSES),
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
            status = "gelé" if freeze else "dégelé"
            print(f"[Model] Backbone {status}")

    def freeze_selective(self, num_layers_to_freeze: int = 6):
        """Gèle les premières couches du transformateur."""
        if self.use_ast:
            for i, layer in enumerate(self.backbone.layer):
                for p in layer.parameters():
                    p.requires_grad = (i >= num_layers_to_freeze)
            print(f"[Model] {num_layers_to_freeze} premières couches gelées")

    def _run_backbone(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        if self.use_ast:
            cls = self.cls_token.expand(B, -1, -1)
            x = torch.cat([cls, x], dim=1)
            seq_len = x.size(1)
            pos = self.pos_embed[:, :seq_len, :] if seq_len <= self.pos_embed.size(1) else \
                  F.interpolate(self.pos_embed.permute(0, 2, 1), size=seq_len, mode="linear").permute(0, 2, 1)
            x = x + pos
            out = self.backbone(x)
            return self.ast_norm(out.last_hidden_state)
        return self.backbone(x).last_hidden_state

    def forward(self, mel: torch.Tensor, mfcc=None, cqt=None) -> Tuple[torch.Tensor, torch.Tensor]:
        tokens = self.projector(mel)
        enc = self._run_backbone(tokens)
        cls_out = enc[:, 0, :]
        avg_out = enc[:, 1:, :].mean(dim=1)
        pooled = (cls_out + avg_out) / 2.0
        logits = self.classifier(pooled)
        proto_sim = logits.unsqueeze(1).expand(-1, enc.size(1), -1)
        return logits, proto_sim

    def get_param_groups(self, lr_base: float, lr_backbone: float):
        backbone_params = list(self.backbone.parameters()) if self.use_ast else []
        backbone_ids = {id(p) for p in backbone_params}
        other_params = [p for p in self.parameters() if id(p) not in backbone_ids]
        return [{"params": backbone_params, "lr": lr_backbone}, {"params": other_params, "lr": lr_base}]

    def count_params(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}
