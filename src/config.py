"""
config.py v6 — Stratégie anti-overfitting radicale

DIAGNOSTIC DU RUN v5 (log analysé) :
  - Train-Recall=0.98 / Val-Recall=0.44 → gap=0.54 → mémorisation pure
  - Le backbone AST (86M) sur-apprend sur ~4000 cycles oversamplés
  - OneCycleLR monte trop vite → surfit avant que val ne converge
  - Dégel full backbone à epoch 10 → gap explose immédiatement (0.26→0.62)
  - Both×7 avec oversampling = les MÊMES cycles répétés 7 fois → mémorisation

CORRECTIONS v6 :
  1. OVERSAMPLE réduit : Both×4 max (pas ×7)
  2. LR backbone encore plus petit : 5e-7 (était 2e-6)
  3. Dégel ultra-progressif : schedule explicite, full backbone jamais avant epoch 28
  4. CyclicLR triangulaire au lieu d'OneCycleLR
  5. DROPOUT : 0.50 (était 0.35)
  6. WEIGHT_DECAY fort backbone : 5e-3
  7. Val ratio 20% au lieu de 15%
  8. Critère de sauvegarde : ICBHI (Se+Sp)/2 au lieu du seul recall
  9. Label smoothing ε=0.10 dans la loss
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
    N_FFT       = 1024
    HOP_LENGTH  = 128
    N_MELS      = 128
    F_MIN       = 50.0
    F_MAX       = 8000.0
    SPEC_TIME   = 313

    # ─── Dataset ──────────────────────────────────────────────────────────────
    CLASSES    = ["Normal", "Crackle", "Wheeze", "Both"]
    N_CLASSES  = 4
    CLASS_FREQ = [0.5286, 0.2703, 0.1284, 0.0727]

    # CORRECTION 1 : Both×4 au lieu de ×7 — moins de doublons mémorisables
    OVERSAMPLE = {0: 1, 1: 2, 2: 3, 3: 4}

    # ─── Model ────────────────────────────────────────────────────────────────
    D_MODEL        = 768
    DROPOUT        = 0.50          # CORRECTION 5 : 0.35→0.50
    AST_PRETRAINED = "MIT/ast-finetuned-audioset-10-10-0.4593"

    # ─── Training ─────────────────────────────────────────────────────────────
    SEED                = 42
    EPOCHS              = 80
    WARMUP_EPOCHS       = 8
    EARLY_STOP_PATIENCE = 20
    BATCH_SIZE          = 16
    GRAD_ACCUM          = 2
    NUM_WORKERS         = 2

    LR_BASE              = 3e-5
    LR_BACKBONE          = 5e-7   # CORRECTION 2 : 2e-6→5e-7
    LR_WARMUP            = 1e-6
    WEIGHT_DECAY         = 1e-4   # tête classifier
    WEIGHT_DECAY_BACKBONE = 5e-3  # CORRECTION 6 : fort sur backbone

    GRAD_CLIP = 0.5

    # CORRECTION 3 : schedule dégel explicite {epoch: n_couches}
    # Jamais full avant epoch 28
    UNFREEZE_SCHEDULE = {
        12: 2,
        16: 4,
        22: 8,
        28: 12,  # full (12 couches AST)
    }

    # ─── Loss ─────────────────────────────────────────────────────────────────
    W_ASL           = 0.50
    W_CBFL          = 0.20
    W_PROTO         = 0.00
    W_SOFT_RECALL   = 0.30
    GAMMA_NEG       = 3    # réduit : 5→3
    GAMMA_POS       = 0
    FOCAL_GAMMA     = 2.0
    LABEL_SMOOTHING = 0.10  # CORRECTION 9

    # ─── Scheduler CyclicLR ───────────────────────────────────────────────────
    # CORRECTION 4 : triangulaire, oscille entre base et max
    CYCLIC_BASE_LR = 1e-6
    CYCLIC_MAX_LR  = 3e-5
    CYCLIC_STEP_UP = 50   # batches pour la montée

    # ─── Validation ───────────────────────────────────────────────────────────
    VAL_RATIO = 0.20   # CORRECTION 7 : 15%→20%

    # ─── Threshold ────────────────────────────────────────────────────────────
    THRESHOLD_BETA = 2.0

    # CORRECTION 8 : sauvegarder sur ICBHI et non sur le seul recall
    SAVE_ON_ICBHI = True

    # ─── Misc ─────────────────────────────────────────────────────────────────
    DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"
    USE_AMP = True

    @classmethod
    def make_dirs(cls):
        os.makedirs(cls.OUTPUT_DIR, exist_ok=True)
        os.makedirs(cls.CACHE_DIR,  exist_ok=True)
