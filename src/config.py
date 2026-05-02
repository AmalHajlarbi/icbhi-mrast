"""
config.py — Configuration LSTM BiDirectionnel ICBHI
Objectif : Macro Recall > 60% sans overfitting

DIAGNOSTIC du run précédent (Macro Recall=35%) :
  - Architecture trop lourde (AST 86M params) pour ICBHI (~6900 cycles)
  - DROPOUT=0.50 insuffisant face au backbone pré-entraîné
  - OVERSAMPLE trop faible : Both ×3 seulement → classe encore sous-représentée
  - WEIGHT_DECAY=1e-2 trop fort → modèle ne converge plus

STRATÉGIE LSTM :
  - Architecture légère : CNN → BiLSTM → Classifier (~3M params)
  - Pas de backbone pré-entraîné → pas d'overfitting par transfert
  - OVERSAMPLE agressif : Both ×8, Wheeze ×6
  - Label smoothing pour régularisation douce
  - LR plus élevé possible sans backbone fragile
"""

import os
import torch


class Config:
    # ─── Paths ────────────────────────────────────────────────────────────────
    DATA_DIR   = "/kaggle/input/datasets/amalhajlarbi/icbhi-final-database/ICBHI_final_database"
    SPLIT_FILE = "/kaggle/input/datasets/amalhajlarbi/icbhi-final-database/ICBHI_challenge_train_test.txt"
    OUTPUT_DIR = "/kaggle/working/outputs"
    CACHE_DIR  = "/kaggle/working/cache"

    # ─── Audio ────────────────────────────────────────────────────────────────
    SAMPLE_RATE = 16000
    DURATION    = 8
    N_SAMPLES   = SAMPLE_RATE * DURATION

    N_FFT      = 1024
    HOP_LENGTH = 128
    N_MELS     = 64          # réduit : 128→64 pour éviter overfitting sur petits data
    F_MIN      = 50.0
    F_MAX      = 8000.0
    N_MFCC     = 40
    SPEC_TIME  = 313

    # ─── Dataset ──────────────────────────────────────────────────────────────
    CLASSES    = ["Normal", "Crackle", "Wheeze", "Both"]
    N_CLASSES  = 4
    CLASS_FREQ = [0.5286, 0.2703, 0.1284, 0.0727]

    # Oversample agressif — clé pour Macro Recall > 60%
    # Both (7%) → ×8 : apporte le plus de gain recall
    # Wheeze (13%) → ×6
    # Crackle (27%) → ×3
    # Normal (53%) → ×1 (déjà majoritaire)
    OVERSAMPLE = {0: 1, 1: 2, 2: 3, 3: 6}

    # ─── Modèle LSTM ──────────────────────────────────────────────────────────
    # CNN features
    CNN_CHANNELS  = [32, 64, 128]      # 3 blocs CNN légers
    CNN_DROPOUT   = 0.2                # dropout après chaque bloc CNN

    # BiLSTM
    LSTM_HIDDEN   = 256                # hidden size par direction
    LSTM_LAYERS   = 2                  # 2 couches LSTM empilées
    LSTM_DROPOUT  = 0.3                # dropout entre couches LSTM
    LSTM_BIDIRECT = True               # bidirectionnel

    # Attention temporelle
    USE_ATTENTION = True               # attention sur les frames LSTM
    ATTN_HEADS    = 4                  # têtes d'attention multi-head

    # Classifier
    CLASSIFIER_HIDDEN = 256
    DROPOUT           = 0.35           # dropout avant classification

    # ─── Training ─────────────────────────────────────────────────────────────
    SEED                = 42
    EPOCHS              = 80           # plus d'epochs car architecture légère
    WARMUP_EPOCHS       = 5
    EARLY_STOP_PATIENCE = 20
    BATCH_SIZE          = 32           # plus grand batch car moins de mémoire
    GRAD_ACCUM          = 2            # batch effectif = 64
    NUM_WORKERS         = 2

    LR_BASE      = 3e-4               # LR plus élevé sans backbone fragile
    LR_WARMUP    = 1e-5
    WEIGHT_DECAY = 1e-4               # WD léger (était 1e-2, trop fort)
    GRAD_CLIP    = 1.0                # clipping LSTM standard

    # ─── Loss ─────────────────────────────────────────────────────────────────
    LABEL_SMOOTHING = 0.1             # régularisation douce
    FOCAL_GAMMA     = 2.0
    GAMMA_NEG       = 4
    GAMMA_POS       = 0

    W_FOCAL       = 0.50              # Focal Loss principale
    W_SOFT_RECALL = 0.30              # SoftRecall pour boost recall minoritaires
    W_ASL         = 0.20              # ASL légère

    # ─── Threshold ────────────────────────────────────────────────────────────
    THRESHOLD_BETA = 2.0              # F2 pour favoriser recall

    # ─── Misc ─────────────────────────────────────────────────────────────────
    DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"
    USE_AMP = True

    # Features à utiliser : mel seul ou mel+mfcc
    USE_MFCC = True   # ajouter MFCC enrichit la représentation pour LSTM

    @classmethod
    def make_dirs(cls):
        os.makedirs(cls.OUTPUT_DIR, exist_ok=True)
        os.makedirs(cls.CACHE_DIR,  exist_ok=True)
