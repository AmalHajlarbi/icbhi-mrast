"""
config.py — Hyperparamètres MR-AST optimisés pour maximiser le Recall
Objectif : battre AST+SAM (Se=68.31%, Sp=67.89%, ICBHI=68.10%)

Changements vs version initiale :
  - EPOCHS         : 40  → 60   (plus de temps de convergence)
  - WARMUP_EPOCHS  : 4   → 6
  - LR_BASE        : 5e-5 → 3e-5 (plus stable avec ASAM)
  - LR_BACKBONE    : 5e-6 → 2e-6 (backbone AST plus doucement)
  - OVERSAMPLE     : {0:1,1:2,2:4,3:6} → {0:1,1:3,2:6,3:10} (plus agressif)
  - W_ASL          : 0.50 → 0.60 (recall-focused loss prioritaire)
  - W_CBFL         : 0.30 → 0.25
  - W_PROTO        : 0.20 → 0.15
  - GAMMA_NEG      : 4   → 6    (downweight négatifs plus agressif)
  - THRESHOLD_BETA : 2.0 → 3.0  (optimisation seuils encore plus recall)
  - CURRICULUM_HARD_EPOCH : 10 → 15
  - DROPOUT        : 0.30 → 0.25 (moins de dropout = moins de recall perdu)
"""

import os
import torch


class Config:
    # ─── Paths ────────────────────────────────────────────────────────────────
    DATA_DIR   = "/kaggle/input/respiratory-sound-database/Respiratory_Sound_Database/Respiratory_Sound_Database/audio_and_txt_files"
    SPLIT_FILE = "/kaggle/input/respiratory-sound-database/Respiratory_Sound_Database/Respiratory_Sound_Database/patient_list_foldwise.txt"
    OUTPUT_DIR = "/kaggle/working/outputs"
    CACHE_DIR  = "/kaggle/working/cache"

    # ─── Audio ────────────────────────────────────────────────────────────────
    SAMPLE_RATE  = 16000
    DURATION     = 8
    N_SAMPLES    = SAMPLE_RATE * DURATION          # 128 000

    # Mel
    N_FFT        = 1024
    HOP_LENGTH   = 128
    N_MELS       = 128
    F_MIN        = 50.0
    F_MAX        = 8000.0

    # MFCC
    N_MFCC       = 40

    # CQT — bugfix Nyquist (84 bins max safe pour sr=16000)
    N_CQT_BINS          = 84
    CQT_BINS_PER_OCTAVE = 12

    # Target spectrogram width
    SPEC_TIME    = 313

    # ─── Dataset ──────────────────────────────────────────────────────────────
    CLASSES    = ["Normal", "Crackle", "Wheeze", "Both"]
    N_CLASSES  = 4
    CLASS_FREQ = [0.5286, 0.2703, 0.1284, 0.0727]
    TEST_FOLD  = "test"

    # ─── Model ────────────────────────────────────────────────────────────────
    D_MODEL        = 768
    DROPOUT        = 0.25           # ↓ 0.30 → 0.25 : moins de recall perdu
    AST_PRETRAINED = "MIT/ast-finetuned-audioset-10-10-0.4593"

    # ─── Training ─────────────────────────────────────────────────────────────
    SEED          = 42
    EPOCHS        = 60              # ↑ 40 → 60 : convergence plus complète
    WARMUP_EPOCHS = 6               # ↑ 4  → 6
    BATCH_SIZE    = 8
    GRAD_ACCUM    = 4               # batch effectif = 32
    NUM_WORKERS   = 2

    # Optimizer — LR réduits pour meilleure stabilité ASAM
    LR_BASE      = 3e-5             # ↓ 5e-5 → 3e-5
    LR_WARMUP    = 1e-6
    LR_BACKBONE  = 2e-6             # ↓ 5e-6 → 2e-6
    WEIGHT_DECAY = 1e-4

    # ASAM — inchangé
    RHO_ASAM = 0.5
    ETA_ASAM = 0.01

    # Loss weights — plus de poids sur ASL (recall-focused)
    W_ASL   = 0.60                  # ↑ 0.50 → 0.60
    W_CBFL  = 0.25                  # ↓ 0.30 → 0.25
    W_PROTO = 0.15                  # ↓ 0.20 → 0.15

    # ASL — downweight négatifs plus agressif
    GAMMA_NEG   = 6                 # ↑ 4 → 6
    FOCAL_GAMMA = 2.0

    # Oversampling — beaucoup plus agressif sur les classes rares
    # Normal:1, Crackle:3 (×1.5), Wheeze:6 (×1.5), Both:10 (×1.67)
    OVERSAMPLE = {0: 1, 1: 3, 2: 6, 3: 10}

    # Threshold optimisation orientée recall
    THRESHOLD_BETA = 3.0            # ↑ 2.0 → 3.0 (F3 : recall >> precision)

    # Curriculum
    CURRICULUM_HARD_EPOCH = 15      # ↑ 10 → 15

    # ─── Misc ─────────────────────────────────────────────────────────────────
    DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"
    USE_AMP   = False 
    SAVE_BEST_BY = "recall"

    @classmethod
    def make_dirs(cls):
        os.makedirs(cls.OUTPUT_DIR, exist_ok=True)
        os.makedirs(cls.CACHE_DIR,  exist_ok=True)
