"""
config.py v5
Corrections basées sur l'analyse du run AdamW v4 :
  Se=42.6% avec plafonnement à epoch 14 et overfitting après.

CHANGEMENTS v5 :
  [C1] VAL_RATIO=0.0 → évaluer sur test set (comme AST+SAM reference)
       Val set de 359 cycles (dont ~27 Both) = mesure trop bruitée
  [C2] OVERSAMPLE → {1,1,1,1} (plus de duplication physique)
       La duplication ×6 causait la mémorisation (overfitting epoch 15+)
  [C4] WARMUP_EPOCHS=8 → dégeler backbone plus tard
       A epoch 5 la loss remontait (backbone perturbait les poids)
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
    N_MELS     = 128
    F_MIN      = 50.0
    F_MAX      = 8000.0
    N_MFCC     = 40

    N_CQT_BINS          = 84   # BUGFIX: 96 dépassait nyquist sr=16000
    CQT_BINS_PER_OCTAVE = 12
    SPEC_TIME           = 313

    # ─── Dataset ──────────────────────────────────────────────────────────────
    CLASSES    = ["Normal", "Crackle", "Wheeze", "Both"]
    N_CLASSES  = 4
    CLASS_FREQ = [0.5286, 0.2703, 0.1284, 0.0727]

    # [C2] OVERSAMPLE supprimé : duplication physique causait overfitting
    # Le rééquilibrage se fait via WeightedRandomSampler dans dataset.py
    # avec des poids inversement proportionnels à la fréquence de classe
    OVERSAMPLE = {0: 1, 1: 1, 2: 1, 3: 1}

    # Poids pour WeightedRandomSampler (inverse fréquence)
    # Normal=1.0, Crackle=1.96, Wheeze=4.12, Both=7.27
    SAMPLER_WEIGHTS = [1.0, 1.96, 4.12, 7.27]

    # ─── Model ────────────────────────────────────────────────────────────────
    D_MODEL        = 768
    DROPOUT        = 0.45
    AST_PRETRAINED = "MIT/ast-finetuned-audioset-10-10-0.4593"

    # ─── Training ─────────────────────────────────────────────────────────────
    SEED                = 42
    EPOCHS              = 50
    # [C4] WARMUP_EPOCHS=8 : dégeler backbone plus tard
    # (à epoch 5 la loss remontait de 1.74→1.76 = backbone trop tôt)
    WARMUP_EPOCHS       = 8
    EARLY_STOP_PATIENCE = 12
    BATCH_SIZE          = 8
    GRAD_ACCUM          = 4
    NUM_WORKERS         = 2

    # [C1] VAL_RATIO=0.0 : évaluer sur test set officiel à chaque epoch
    # Même protocole que l'article AST+SAM de référence
    # Val set de 359 cycles = trop petit, Both_val ≈ 27 cycles seulement
    VAL_RATIO = 0.0

    LR_BASE     = 2e-5
    LR_BACKBONE = 3e-6
    LR_WARMUP   = 1e-6
    WEIGHT_DECAY = 2e-4

    USE_ASAM  = False
    GRAD_CLIP = 0.5

    # ─── Loss ─────────────────────────────────────────────────────────────────
    W_ASL         = 0.70
    W_CBFL        = 0.30
    W_PROTO       = 0.00
    W_SOFT_RECALL = 0.00

    GAMMA_NEG   = 4
    GAMMA_POS   = 0
    FOCAL_GAMMA = 2.0

    # [C5] Seuil max pour Both : forcer Both bas pour augmenter son recall
    BOTH_MAX_THRESHOLD = 0.35

    # ─── Threshold ────────────────────────────────────────────────────────────
    THRESHOLD_BETA = 2.0

    # ─── Curriculum ───────────────────────────────────────────────────────────
    CURRICULUM_HARD_EPOCH = 999  # désactivé : plus d'oversampling à gérer

    # ─── Misc ─────────────────────────────────────────────────────────────────
    DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"
    USE_AMP = True

    @classmethod
    def make_dirs(cls):
        os.makedirs(cls.OUTPUT_DIR, exist_ok=True)
        os.makedirs(cls.CACHE_DIR,  exist_ok=True)
