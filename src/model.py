"""
model.py — Architecture MR-AST complète
  Entrée : Mel (1,128,313) + MFCC (1,120,313) + CQT (1,84,313)
  Backbone : AST pré-entraîné (HuggingFace) + adaptateur CNN multi-branche
  Mécanisme : PAG-Attention (Pathology-Aware Gating)
  Sortie : logits (B, 4)
 
  Compatible Kaggle T4 (~3 GB VRAM en batch_size=8)
"""
 
import math
from typing import Dict, Tuple
 
import torch
import torch.nn as nn
import torch.nn.functional as F
 
from config import Config
 
 
# ─── Bloc CNN léger par branche ───────────────────────────────────────────────
 
class BranchCNN(nn.Module):
    """
    CNN léger pour normaliser et projeter chaque représentation audio
    vers un espace commun compatible AST.
    Entrée : (B, 1, F_in, T)  →  Sortie : (B, D_MODEL, 1, T_out)
    """
 
    def __init__(self, freq_in: int, d_model: int = Config.D_MODEL):
        super().__init__()
        self.net = nn.Sequential(
            # Bloc 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=(2, 1)),  # réduire freq seulement
            # Bloc 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=(2, 1)),
            # Réduction fréquentielle vers 1
            nn.AdaptiveAvgPool2d((1, None)),    # (B, 256, 1, T)
        )
        # Projection vers d_model
        self.proj = nn.Sequential(
            nn.Conv1d(256, d_model, kernel_size=1, bias=False),
            nn.BatchNorm1d(d_model),
        )
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, F, T) → (B, D_MODEL, T)"""
        h = self.net(x)           # (B, 256, 1, T)
        h = h.squeeze(2)          # (B, 256, T)
        h = self.proj(h)          # (B, D_MODEL, T)
        return h
 
 
# ─── PAG-Attention (Pathology-Aware Gating) ──────────────────────────────────
 
class PAGAttention(nn.Module):
    """
    Mécanisme d'attention guidé par prototypes pathologiques.
 
    Chaque classe possède un vecteur prototype P_k ∈ R^D appris.
    La similarité cosinus entre les features et ces prototypes génère
    des gates qui amplifient les features discriminantes des classes rares.
 
    Contribution originale : boost asymétrique w_class pour classes minoritaires.
    """
 
    def __init__(
        self,
        d_model: int     = Config.D_MODEL,
        n_classes: int   = Config.N_CLASSES,
        temperature: float = 0.07,
        # Boost asymétrique : [Normal, Crackle, Wheeze, Both]
        class_boost: Tuple[float, ...] = (1.0, 1.3, 1.8, 2.0),
    ):
        super().__init__()
        # Prototypes apprenables
        self.prototypes  = nn.Parameter(torch.randn(n_classes, d_model))
        self.temperature = nn.Parameter(torch.tensor(temperature))
        # Boost asymétrique (non appris — décision clinique)
        self.register_buffer(
            "class_boost",
            torch.tensor(class_boost, dtype=torch.float32)
        )
        self.norm = nn.LayerNorm(d_model)
        self._init_prototypes()
 
    def _init_prototypes(self) -> None:
        nn.init.xavier_uniform_(self.prototypes.data.unsqueeze(0))
        self.prototypes.data = self.prototypes.data.squeeze(0)
 
    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x : (B, T, D)
        →  attended : (B, T, D)
           proto_sim : (B, T, n_classes)   ← utilisé dans PrototypeLoss
        """
        # Normalisation pour similarité cosinus
        x_n = F.normalize(x, dim=-1)                          # (B, T, D)
        p_n = F.normalize(self.prototypes, dim=-1)            # (K, D)
 
        # Similarité cosinus entre chaque token et chaque prototype
        sim = torch.einsum("btd,kd->btk", x_n, p_n)          # (B, T, K)
        sim = sim / (self.temperature.abs() + 1e-6)
 
        # Gate softmax + boost asymétrique
        gate = torch.softmax(sim, dim=-1)                     # (B, T, K)
        gate = gate * self.class_boost.view(1, 1, -1)        # broadcast boost
 
        # Agrégation : gate scalaire par token
        gate_scalar = gate.sum(dim=-1, keepdim=True)          # (B, T, 1)
 
        # Modulation résiduelle
        attended = self.norm(x * gate_scalar + x)             # (B, T, D)
        return attended, sim
 
 
# ─── Encodeur Transformer léger (remplacement AST pour compatibilité) ─────────
 
class LightTransformerEncoder(nn.Module):
    """
    Encodeur Transformer léger quand le modèle AST pré-entraîné
    n'est pas disponible. 6 couches, 8 têtes, d_model=768.
    Utilisé en fallback.
    """
 
    def __init__(self, d_model: int = Config.D_MODEL,
                 nhead: int = 8, num_layers: int = 6,
                 dim_ff: int = 2048, dropout: float = Config.DROPOUT,
                 max_seq_len: int = Config.SPEC_TIME + 2):
        super().__init__()
        self.pos_embed = nn.Embedding(max_seq_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=dim_ff, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers,
                                             enable_nested_tensor=False)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D) → (B, T+1, D)"""
        B, T, D = x.shape
        cls = self.cls_token.expand(B, -1, -1)          # (B, 1, D)
        x   = torch.cat([cls, x], dim=1)                # (B, T+1, D)
        positions = torch.arange(T + 1, device=x.device)
        x = x + self.pos_embed(positions).unsqueeze(0)
        return self.encoder(x)
 
 
# ─── Tentative chargement AST HuggingFace ────────────────────────────────────
 
def _try_load_ast(pretrained_name: str) -> Tuple[nn.Module, bool]:
    """
    Tente de charger AST depuis HuggingFace.
    Retourne (modèle, succès).
    En cas d'échec (hors ligne Kaggle), utilise le Transformer léger.
    """
    try:
        from transformers import ASTModel, ASTConfig
        print(f"[Model] Loading pretrained AST: {pretrained_name}")
        ast_model = ASTModel.from_pretrained(pretrained_name)
        return ast_model, True
    except Exception as e:
        print(f"[Model] AST pretrained unavailable ({e}). Using LightTransformer.")
        return None, False
 
 
# ─── Tête de fusion multi-branche ────────────────────────────────────────────
 
class MultiRepFusion(nn.Module):
    """
    Fusionne les 3 branches (Mel, MFCC, CQT) via attention cross-modale.
    Entrée : 3 tenseurs de forme (B, D, T)
    Sortie : (B, T, D)  (format pour Transformer)
    """
 
    def __init__(self, d_model: int = Config.D_MODEL):
        super().__init__()
        # Pondération apprise des 3 branches
        self.branch_weights = nn.Parameter(torch.ones(3) / 3.0)
        # Attention croisée entre branches
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=8, dropout=0.1, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)
 
    def forward(
        self,
        mel_feat:  torch.Tensor,    # (B, D, T)
        mfcc_feat: torch.Tensor,    # (B, D, T)
        cqt_feat:  torch.Tensor,    # (B, D, T)
    ) -> torch.Tensor:
        # Normalisation softmax des poids de branche
        w = torch.softmax(self.branch_weights, dim=0)
 
        # Fusion pondérée → (B, D, T) → (B, T, D)
        fused = (w[0] * mel_feat + w[1] * mfcc_feat + w[2] * cqt_feat)
        fused = fused.permute(0, 2, 1)   # (B, T, D)
 
        # Mel comme query, MFCC+CQT comme clé/valeur (cross-modal)
        mel_t  = mel_feat.permute(0, 2, 1)   # (B, T, D)
        mfcc_t = mfcc_feat.permute(0, 2, 1)
        attn_out, _ = self.cross_attn(mel_t, mfcc_t, mfcc_t)
 
        out = self.norm(fused + 0.3 * attn_out)
        return out   # (B, T, D)
 
 
# ─── Architecture principale MR-AST ──────────────────────────────────────────
 
class MRAST(nn.Module):
    """
    Multi-Representation Audio Spectrogram Transformer.
 
    Pipeline :
        [Mel(1,128,313)]  → BranchCNN → (B,768,313)  ─┐
        [MFCC(1,120,313)] → BranchCNN → (B,768,313)  ─┤→ MultiRepFusion →
        [CQT(1,84,313)]   → BranchCNN → (B,768,313)  ─┘
        (B,313,768) → Transformer Encoder → PAGAttention → AvgPool → MLP → (B,4)
    """
 
    def __init__(self, pretrained: bool = True):
        super().__init__()
 
        # ── Branches CNN ──────────────────────────────────────────────────
        self.mel_branch  = BranchCNN(freq_in=Config.N_MELS,         d_model=Config.D_MODEL)
        self.mfcc_branch = BranchCNN(freq_in=Config.N_MFCC * 3,     d_model=Config.D_MODEL)
        self.cqt_branch  = BranchCNN(freq_in=Config.N_CQT_BINS,     d_model=Config.D_MODEL)
 
        # ── Fusion multi-représentation ───────────────────────────────────
        self.fusion = MultiRepFusion(d_model=Config.D_MODEL)
 
        # ── Backbone Transformer ──────────────────────────────────────────
        ast_model, ast_ok = _try_load_ast(Config.AST_PRETRAINED) if pretrained else (None, False)
 
        if ast_ok:
            # Adapter l'AST : on extrait seulement l'encodeur
            self.backbone   = ast_model.encoder
            self.use_ast    = True
            # Embedding de position compatible avec notre longueur de séquence
            self.pos_embed  = nn.Parameter(
                torch.zeros(1, Config.SPEC_TIME + 1, Config.D_MODEL)
            )
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
            self.cls_token  = nn.Parameter(torch.zeros(1, 1, Config.D_MODEL))
            nn.init.trunc_normal_(self.cls_token, std=0.02)
            self.ast_norm   = nn.LayerNorm(Config.D_MODEL)
        else:
            self.backbone   = LightTransformerEncoder(d_model=Config.D_MODEL)
            self.use_ast    = False
 
        # ── PAG-Attention ─────────────────────────────────────────────────
        self.pag = PAGAttention(d_model=Config.D_MODEL, n_classes=Config.N_CLASSES)
 
        # ── Tête de classification ────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.LayerNorm(Config.D_MODEL),
            nn.Linear(Config.D_MODEL, 512),
            nn.GELU(),
            nn.Dropout(Config.DROPOUT),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Dropout(Config.DROPOUT / 2),
            nn.Linear(128, Config.N_CLASSES),
        )
 
        self._init_weights()
 
    def _init_weights(self) -> None:
        for m in [self.mel_branch, self.mfcc_branch, self.cqt_branch,
                  self.fusion, self.classifier]:
            for p in m.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)
 
    def _run_backbone(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D) → (B, T', D)"""
        if self.use_ast:
            B, T, D = x.shape
            cls  = self.cls_token.expand(B, -1, -1)     # (B,1,D)
            x    = torch.cat([cls, x], dim=1)            # (B,T+1,D)
            # Interpoler pos_embed si besoin
            if x.size(1) != self.pos_embed.size(1):
                pos = F.interpolate(
                    self.pos_embed.permute(0, 2, 1),
                    size=x.size(1), mode="linear", align_corners=False
                ).permute(0, 2, 1)
            else:
                pos = self.pos_embed
            x  = x + pos
            out = self.backbone(x).last_hidden_state
            out = self.ast_norm(out)
            return out   # (B, T+1, D)
        else:
            return self.backbone(x)   # (B, T+1, D)
 
    def forward(
        self,
        mel:  torch.Tensor,    # (B, 1, 128, 313)
        mfcc: torch.Tensor,    # (B, 1, 120, 313)
        cqt:  torch.Tensor,    # (B, 1,  84, 313)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Retourne :
            logits    : (B, N_CLASSES)
            proto_sim : (B, T, N_CLASSES)  ← pour PrototypeLoss
        """
        # ── Extraction par branche CNN ────────────────────────────────────
        mel_f  = self.mel_branch(mel)    # (B, D, T)
        mfcc_f = self.mfcc_branch(mfcc)  # (B, D, T)
        cqt_f  = self.cqt_branch(cqt)   # (B, D, T)
 
        # ── Fusion multi-représentation → (B, T, D) ───────────────────────
        fused = self.fusion(mel_f, mfcc_f, cqt_f)   # (B, T, D)
 
        # ── Backbone Transformer ──────────────────────────────────────────
        enc = self._run_backbone(fused)              # (B, T', D)
 
        # ── PAG-Attention ─────────────────────────────────────────────────
        attended, proto_sim = self.pag(enc)          # (B, T', D), (B, T', K)
 
        # ── Pooling → Classification ──────────────────────────────────────
        pooled = attended.mean(dim=1)                # (B, D)
        logits = self.classifier(pooled)             # (B, N_CLASSES)
 
        return logits, proto_sim
 
    def get_param_groups(self, lr_base: float, lr_backbone: float):
        """
        Groupes de paramètres avec LR différentié :
        - backbone pré-entraîné : lr_backbone (plus petit)
        - reste : lr_base
        """
        backbone_params = list(self.backbone.parameters()) if self.use_ast else []
        backbone_ids    = set(id(p) for p in backbone_params)
        other_params    = [p for p in self.parameters() if id(p) not in backbone_ids]
        return [
            {"params": backbone_params, "lr": lr_backbone},
            {"params": other_params,    "lr": lr_base},
        ]
 
    def count_params(self) -> dict:
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}
 
