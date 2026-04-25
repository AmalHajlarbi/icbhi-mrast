"""
config.py — MR-AST stable
Retour aux valeurs de l'article de référence (AST+SAM).
Seules corrections validées conservées.

Ce qui était cassé dans les tentatives précédentes :
  - SoftRecallLoss Normal_weight=1.0  → modèle ignore Normal (1.3% recall)
  - Label smoothing 0.10              → perturbe convergence ASL
  - VAL_RATIO=0.25                    → trop peu de données train
  - OVERSAMPLE modifié                → biais incompatible avec la loss

Solution : ASL + CBFL uniquement, oversample original, pas de label smoothing.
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
    DROPOUT        = 0.30
    AST_PRETRAINED = "MIT/ast-finetuned-audioset-10-10-0.4593"

    # ─── Training ─────────────────────────────────────────────────────────────
    SEED          = 42
    EPOCHS        = 50
    WARMUP_EPOCHS = 5
    BATCH_SIZE    = 16
    GRAD_ACCUM    = 2                   # batch effectif = 32
    NUM_WORKERS   = 2
    VAL_RATIO     = 0.15               # article original

    # Optimizer
    LR_BASE      = 3e-5
    LR_WARMUP    = 1e-6
    LR_BACKBONE  = 3e-6
    WEIGHT_DECAY = 1e-4
    GRAD_CLIP    = 1.0

    # ASAM
    RHO_ASAM = 0.5
    ETA_ASAM = 0.01

    # ─── Loss — ASL + CBFL uniquement ────────────────────────────────────────
    W_ASL    = 0.60
    W_CBFL   = 0.40
    W_PROTO  = 0.00
    W_RECALL = 0.00                    # SoftRecallLoss désactivée

    GAMMA_NEG       = 4
    FOCAL_GAMMA     = 2.0
    LABEL_SMOOTHING = 0.0              # désactivé

    # Oversampling article original
    OVERSAMPLE = {0: 1, 1: 2, 2: 4, 3: 6}

    # Early stopping
    PATIENCE            = 10
    EARLY_STOP_PATIENCE = 10

    # Threshold
    THRESHOLD_BETA        = 2.0
    CURRICULUM_HARD_EPOCH = 10

    # ─── Misc ─────────────────────────────────────────────────────────────────
    DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
    USE_AMP      = True
    SAVE_BEST_BY = "recall"

    @classmethod
    def make_dirs(cls):
        os.makedirs(cls.OUTPUT_DIR, exist_ok=True)
        os.makedirs(cls.CACHE_DIR,  exist_ok=True)
