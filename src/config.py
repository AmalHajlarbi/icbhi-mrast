"""
config.py — MR-AST v2 : correction overfitting
Problèmes identifiés dans les logs :
  1. Oversampling trop agressif  → biais vers Crackle/Wheeze
  2. Val set trop petit (15%)   → early stopping instable
  3. Dropout trop faible (0.25) → généralisation insuffisante
  4. EPOCHS=60 trop long        → overfitting garanti sans régularisation

Corrections :
  - OVERSAMPLE : {0:1,1:2,2:4,3:6} → {0:1,1:2,2:3,3:4}  moins agressif
  - VAL_RATIO  : 0.15 → 0.25                              val set plus fiable
  - DROPOUT    : 0.25 → 0.40                              plus de régularisation
  - EPOCHS     : 50   → 40                                convergence plus tôt
  - PATIENCE   : 12   → 8                                 stop plus tôt
  - WEIGHT_DECAY : 1e-4 → 3e-4                            L2 plus fort
  - LR_BASE    : 2e-5 → 1e-5                              LR plus conservatif
  - LABEL_SMOOTHING : 0.1                                  [NOUVEAU] réduction overfit
"""

import os
import torch


class Config:
    # ─── Paths ────────────────────────────────────────────────────────────────
    DATA_DIR   = "/kaggle/input/respiratory-sound-database/Respiratory_Sound_Database/Respiratory_Sound_Database/audio_and_txt_files"
    SPLIT_FILE = "/kaggle/working/ICBHI_challenge_train_test.txt"
    OUTPUT_DIR = "/kaggle/working/outputs"
    CACHE_DIR  = "/kaggle/working/cache"

    # ─── Audio ────────────────────────────────────────────────────────────────
    SAMPLE_RATE         = 16000
    DURATION            = 8
    N_SAMPLES           = SAMPLE_RATE * DURATION

    N_FFT               = 1024
    HOP_LENGTH          = 128
    N_MELS              = 128
    F_MIN               = 50.0
    F_MAX               = 8000.0
    N_MFCC              = 40
    N_CQT_BINS          = 84
    CQT_BINS_PER_OCTAVE = 12
    SPEC_TIME           = 313

    # ─── Dataset ──────────────────────────────────────────────────────────────
    CLASSES    = ["Normal", "Crackle", "Wheeze", "Both"]
    N_CLASSES  = 4
    CLASS_FREQ = [0.5286, 0.2703, 0.1284, 0.0727]
    TEST_FOLD  = "test"

    # ─── Model ────────────────────────────────────────────────────────────────
    D_MODEL        = 768
    DROPOUT        = 0.40                  # ↑ 0.25 → 0.40 : régularisation
    AST_PRETRAINED = "MIT/ast-finetuned-audioset-10-10-0.4593"

    # ─── Training ─────────────────────────────────────────────────────────────
    SEED          = 42
    EPOCHS        = 40                     # ↓ 50 → 40
    WARMUP_EPOCHS = 5
    BATCH_SIZE    = 16                     # ↑ 8→16 : gradient moins bruité
    GRAD_ACCUM    = 2                      # batch effectif = 32 (inchangé)
    NUM_WORKERS   = 2

    VAL_RATIO     = 0.25                   # ↑ 0.15 → 0.25 : val set fiable

    # Optimizer
    LR_BASE      = 1e-5                    # ↓ 2e-5 → 1e-5
    LR_WARMUP    = 1e-6
    LR_BACKBONE  = 2e-6
    WEIGHT_DECAY = 3e-4                    # ↑ 1e-4 → 3e-4 : L2 plus fort

    # ASAM (conservé)
    RHO_ASAM = 0.5
    ETA_ASAM = 0.01

    # Loss
    W_ASL   = 0.70                         # ASL dominante
    W_CBFL  = 0.30                         # CBFL complémentaire
    W_PROTO = 0.00                         # Proto désactivé (instable)

    GAMMA_NEG      = 4                     # ↓ 6→4 : moins agressif
    FOCAL_GAMMA    = 2.0
    LABEL_SMOOTHING = 0.10                 # [NOUVEAU] réduit la sur-confiance

    # Oversampling MODÉRÉ — évite le biais vers Crackle/Wheeze
    # Ancien : {0:1, 1:2, 2:4, 3:6} → trop déséquilibré
    # Nouveau : {0:1, 1:2, 2:3, 3:4} → plus proche de la réalité
    OVERSAMPLE = {0: 1, 1: 2, 2: 3, 3: 4}

    # Early stopping
    PATIENCE            = 8               # ↓ 12 → 8
    EARLY_STOP_PATIENCE = 8               # alias utilisé dans train.py
 
    # Gradient clipping
    GRAD_CLIP = 0.5                       # max_norm dans clip_grad_norm_
 
    # Threshold optimisation
    THRESHOLD_BETA        = 2.0
    CURRICULUM_HARD_EPOCH = 8

    # ─── Misc ─────────────────────────────────────────────────────────────────
    DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
    USE_AMP      = True
    SAVE_BEST_BY = "recall"

    @classmethod
    def make_dirs(cls):
        os.makedirs(cls.OUTPUT_DIR, exist_ok=True)
        os.makedirs(cls.CACHE_DIR,  exist_ok=True)
