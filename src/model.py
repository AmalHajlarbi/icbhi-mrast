import torch
import torch.nn as nn
import torch.nn.functional as F
from config import Config

class MRAST_LSTM(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.projector = MelProjector() # Identique à votre v5

        # --- Backbone AST ---
        ast_model, ast_ok = _try_load_ast(Config.AST_PRETRAINED) if pretrained else (None, False)
        if ast_ok:
            self.backbone = ast_model.encoder
            self.use_ast = True
            self.cls_token = nn.Parameter(torch.zeros(1, 1, Config.D_MODEL))
            self.pos_embed = nn.Parameter(torch.zeros(1, 520, Config.D_MODEL))
            self.ast_norm = nn.LayerNorm(Config.D_MODEL)
        else:
            self.backbone = LightTransformerEncoder()
            self.use_ast = False

        # --- [NOUVEAU] Couche Temporelle LSTM ---
        # Le LSTM traite la séquence de tokens sortant de l'AST
        self.lstm = nn.LSTM(
            input_size=Config.D_MODEL,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            bidirectional=True, # Capture le contexte temporel avant et après
            dropout=0.3
        )

        # --- [MODIF B] Classifier optimisé Recall (v5) ---
        # Dimension d'entrée : 512 (256 * 2 car bidirectionnel)
        d = Config.DROPOUT  # 0.35 (selon votre v5)
        self.classifier = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, 512),
            nn.GELU(),
            nn.BatchNorm1d(512),
            nn.Dropout(d),           # 0.35 : préserve les classes rares
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(d / 2),       # 0.175
            nn.Linear(256, Config.N_CLASSES),
        )

    def forward(self, mel: torch.Tensor, mfcc=None, cqt=None) -> Tuple[torch.Tensor, torch.Tensor]:
        # 1. Projection et Backbone
        tokens = self.projector(mel)
        enc = self._run_backbone(tokens) # (B, Seq_Len, 768)
        
        # 2. Extraction de la séquence (on retire le CLS token pour le LSTM)
        sequence = enc[:, 1:, :] 
        
        # 3. Passage dans le LSTM
        lstm_out, _ = self.lstm(sequence) # (B, Seq_Len-1, 512)
        
        # 4. Pooling Hybride pour le Recall
        # On combine la moyenne et le maximum pour ne rater aucun crackle court
        avg_p = lstm_out.mean(dim=1)
        max_p, _ = lstm_out.max(dim=1)
        pooled = (avg_p + max_p) / 2.0
        
        # 5. Classification
        logits = self.classifier(pooled)
        proto_sim = logits.unsqueeze(1).expand(-1, enc.size(1), -1)
        return logits, proto_sim

    def get_param_groups(self, lr_base: float, lr_backbone: float):
        """Gestion des LR différenciés pour stabiliser l'entraînement."""
        backbone_params = list(self.backbone.parameters()) if self.use_ast else []
        backbone_ids = {id(p) for p in backbone_params}
        # On inclut le LSTM dans les paramètres "base" avec un LR plus élevé
        other_params = [p for p in self.parameters() if id(p) not in backbone_ids]
        return [
            {"params": backbone_params, "lr": lr_backbone}, 
            {"params": other_params, "lr": lr_base}
        ]
