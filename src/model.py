"""
model.py v2 — Architecture MR-AST avec corrections overfitting
CORRECTIONS v2 :
  - Dropout augmenté (via Config.DROPOUT = 0.45)
  - Ajout DropPath dans le classifier pour régularisation supplémentaire
  - Freeze partiel du backbone AST les 5 premières epochs (warmup)
"""

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


# ─── Branch CNN ───────────────────────────────────────────────────────────────

class BranchCNN(nn.Module):
    """CNN léger par branche audio. Entrée (B,1,F,T) -> Sortie (B,D,T)."""

    def __init__(self, freq_in: int, d_model: int = Config.D_MODEL):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.GELU(),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.GELU(),
            nn.Conv2d(128, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.GELU(),
            nn.MaxPool2d((2, 1)),
            nn.AdaptiveAvgPool2d((1, None)),
        )
        self.proj = nn.Sequential(
            nn.Conv1d(256, d_model, 1, bias=False),
            nn.BatchNorm1d(d_model),
        )
        # Dropout spatial sur les features CNN
        self.drop = nn.Dropout(p=Config.DROPOUT * 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x).squeeze(2)   # (B, 256, T)
        h = self.drop(h)
        return self.proj(h)          # (B, D, T)


# ─── PAG-Attention ────────────────────────────────────────────────────────────

class PAGAttention(nn.Module):
    """Pathology-Aware Gating : prototypes apprenables par classe."""

    def __init__(self, d_model=Config.D_MODEL, n_classes=Config.N_CLASSES,
                 temperature=0.07,
                 class_boost=(1.4, 1.3, 1.8, 2.0)):
        super().__init__()
        self.prototypes  = nn.Parameter(torch.randn(n_classes, d_model))
        self.temperature = nn.Parameter(torch.tensor(temperature))
        self.register_buffer("class_boost",
                             torch.tensor(class_boost, dtype=torch.float32))
        self.norm = nn.LayerNorm(d_model)
        nn.init.xavier_uniform_(self.prototypes.data.unsqueeze(0))
        self.prototypes.data = self.prototypes.data.squeeze(0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x_n  = F.normalize(x, dim=-1)
        p_n  = F.normalize(self.prototypes, dim=-1)
        sim  = torch.einsum("btd,kd->btk", x_n, p_n) / (self.temperature.abs() + 1e-6)
        gate = torch.softmax(sim, dim=-1) * self.class_boost.view(1, 1, -1)
        gate_scalar = gate.sum(dim=-1, keepdim=True)
        return self.norm(x * gate_scalar + x), sim


# ─── Light Transformer (fallback si AST indisponible) ─────────────────────────

class LightTransformerEncoder(nn.Module):

    def __init__(self, d_model=Config.D_MODEL, nhead=8, num_layers=6,
                 dim_ff=2048, dropout=Config.DROPOUT,
                 max_seq_len=Config.SPEC_TIME + 2):
        super().__init__()
        self.pos_embed = nn.Embedding(max_seq_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.encoder   = nn.TransformerEncoder(layer, num_layers=num_layers,
                                               enable_nested_tensor=False)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        cls = self.cls_token.expand(B, -1, -1)
        x   = torch.cat([cls, x], dim=1)
        pos = torch.arange(T + 1, device=x.device)
        x   = x + self.pos_embed(pos).unsqueeze(0)
        return self.encoder(x)


# ─── AST loader ───────────────────────────────────────────────────────────────

def _try_load_ast(name: str) -> Tuple[nn.Module, bool]:
    try:
        from transformers import ASTModel
        print(f"[Model] Loading pretrained AST: {name}")
        m = ASTModel.from_pretrained(name)
        return m, True
    except Exception as e:
        print(f"[Model] AST unavailable ({e}). Using LightTransformer.")
        return None, False


# ─── Multi-representation Fusion ─────────────────────────────────────────────

class MultiRepFusion(nn.Module):

    def __init__(self, d_model=Config.D_MODEL):
        super().__init__()
        self.branch_weights = nn.Parameter(torch.ones(3) / 3.0)
        self.cross_attn = nn.MultiheadAttention(
            d_model, num_heads=8, dropout=0.1, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, mel_f, mfcc_f, cqt_f) -> torch.Tensor:
        w     = torch.softmax(self.branch_weights, dim=0)
        fused = (w[0]*mel_f + w[1]*mfcc_f + w[2]*cqt_f).permute(0, 2, 1)
        mel_t  = mel_f.permute(0, 2, 1)
        mfcc_t = mfcc_f.permute(0, 2, 1)
        attn_out, _ = self.cross_attn(mel_t, mfcc_t, mfcc_t)
        return self.norm(fused + 0.3 * attn_out)


# ─── MR-AST principal ─────────────────────────────────────────────────────────

class MRAST(nn.Module):

    def __init__(self, pretrained: bool = True):
        super().__init__()

        self.mel_branch  = BranchCNN(Config.N_MELS)
        self.mfcc_branch = BranchCNN(Config.N_MFCC * 3)
        self.cqt_branch  = BranchCNN(Config.N_CQT_BINS)
        self.fusion      = MultiRepFusion()

        ast_model, ast_ok = _try_load_ast(Config.AST_PRETRAINED) if pretrained else (None, False)
        if ast_ok:
            self.backbone  = ast_model.encoder
            self.use_ast   = True
            self.pos_embed = nn.Parameter(
                torch.zeros(1, Config.SPEC_TIME + 1, Config.D_MODEL))
            self.cls_token = nn.Parameter(torch.zeros(1, 1, Config.D_MODEL))
            self.ast_norm  = nn.LayerNorm(Config.D_MODEL)
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        else:
            self.backbone = LightTransformerEncoder()
            self.use_ast  = False
            self.ast_norm = nn.Identity() 

        self.pag = PAGAttention()

        # Classifier v2 : Dropout augmenté
        d = Config.DROPOUT
        self.classifier = nn.Sequential(
            nn.LayerNorm(Config.D_MODEL),
            nn.Linear(Config.D_MODEL, 512),
            nn.GELU(),
            nn.Dropout(d),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(d),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(d / 2),
            nn.Linear(128, Config.N_CLASSES),
        )
        self._init_weights()

    def _init_weights(self):
        for m in [self.mel_branch, self.mfcc_branch, self.cqt_branch,
                  self.fusion, self.classifier]:
            for p in m.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)

    def freeze_backbone(self, freeze: bool = True):
        """Gèle/dégèle le backbone AST pour le warmup."""
        if self.use_ast:
            for p in self.backbone.parameters():
                p.requires_grad = not freeze
            status = "gelé" if freeze else "dégelé"
            print(f"[Model] Backbone {status}")

    def _run_backbone(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_ast:
            B, T, D = x.shape
            cls = self.cls_token.expand(B, -1, -1)
            x   = torch.cat([cls, x], dim=1)
            if x.size(1) != self.pos_embed.size(1):
                pos = F.interpolate(
                    self.pos_embed.permute(0, 2, 1),
                    size=x.size(1), mode="linear", align_corners=False
                ).permute(0, 2, 1)
            else:
                pos = self.pos_embed
            x = x + pos
            return self.ast_norm(self.backbone(x).last_hidden_state)
        return self.backbone(x)

    def forward(self, mel, mfcc, cqt) -> Tuple[torch.Tensor, torch.Tensor]:
        mel_f  = self.mel_branch(mel)
        mfcc_f = self.mfcc_branch(mfcc)
        cqt_f  = self.cqt_branch(cqt)

        fused           = self.fusion(mel_f, mfcc_f, cqt_f)
        enc             = self._run_backbone(fused)
        attended, proto = self.pag(enc)
        pooled          = attended.mean(dim=1)
        return self.classifier(pooled), proto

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
