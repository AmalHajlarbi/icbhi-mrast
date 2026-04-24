"""
config.py v4 — Suppression définitive d'ASAM (cause NaN dans tous les runs)

HISTORIQUE :
  Run 1 : ASAM RHO=0.50 -> NaN epoch 7, puis overfitting
  Run 2 : ASAM RHO=0.05 -> convergence trop lente (loss stagne à 3.1)
  Run 3 : ASAM RHO=0.15 -> NaN epoch 13 (explosion soudaine)
  Run 4 : AdamW pur, pas de ASAM -> objectif Se > 68%

BILAN : ASAM cause des explosions numériques sur ICBHI.
        Le papier de référence AST+SAM utilise SAM (pas ASAM) avec RHO=0.05.
        On revient à AdamW standard avec grad clipping strict.

CE QUI MARCHE (gardé du run 3) :
  ✓ LR_BASE=2e-5  (loss descendait correctement)
  ✓ OVERSAMPLE {0:1,1:2,2:4,3:6}  (Se et Sp montaient)
  ✓ DROPOUT=0.45  (régularisation overfitting)
  ✓ GAMMA_POS=0   (ASL standard recall)

MODIFICATIONS v4 :
  - USE_ASAM=False  -> AdamW pur (fin des NaN)
  - GRAD_CLIP=0.5   -> clipping agressif pour stabilité
  - EPOCHS=50       -> temps pour converger sans NaN
  - EARLY_STOP_PATIENCE=12  -> plus patient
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

    # BUGFIX: 84 bins max pour sr=16000
    N_CQT_BINS          = 84
    CQT_BINS_PER_OCTAVE = 12
    SPEC_TIME           = 313

    # ─── Dataset ──────────────────────────────────────────────────────────────
    CLASSES    = ["Normal", "Crackle", "Wheeze", "Both"]
    N_CLASSES  = 4
    CLASS_FREQ = [0.5286, 0.2703, 0.1284, 0.0727]

    # Run 3 confirmait : OVERSAMPLE fonctionne (Se et Sp montaient)
    # Après oversample : Normal=24%, Crackle=27%, Wheeze=27%, Both=21%
    OVERSAMPLE = {0: 1, 1: 2, 2: 4, 3: 6}

    # ─── Model ────────────────────────────────────────────────────────────────
    D_MODEL        = 768
    DROPOUT        = 0.45
    AST_PRETRAINED = "MIT/ast-finetuned-audioset-10-10-0.4593"

    # ─── Training ─────────────────────────────────────────────────────────────
    SEED                = 42
    EPOCHS              = 50
    WARMUP_EPOCHS       = 5
    EARLY_STOP_PATIENCE = 12
    BATCH_SIZE          = 8
    GRAD_ACCUM          = 4    # batch effectif = 32
    NUM_WORKERS         = 2

    # LR validé au run 3 (loss descendait de 2.01 -> 1.31 en 12 epochs)
    LR_BASE     = 2e-5
    LR_BACKBONE = 3e-6
    LR_WARMUP   = 1e-6
    WEIGHT_DECAY = 2e-4

    # ─── ASAM DÉSACTIVÉ (cause NaN dans tous les runs) ───────────────────────
    USE_ASAM  = False   # ← LA CORRECTION PRINCIPALE
    # Gardé pour compatibilité mais ignoré si USE_ASAM=False
    RHO_ASAM  = 0.05
    ETA_ASAM  = 0.01

    # Gradient clipping strict pour remplacer la stabilisation d'ASAM
    GRAD_CLIP = 0.5     # coupe tous les gradients > 0.5

    # ─── Loss ─────────────────────────────────────────────────────────────────
    W_ASL         = 0.70
    W_CBFL        = 0.30
    W_PROTO       = 0.00
    W_SOFT_RECALL = 0.00   # bugué, supprimé

    GAMMA_NEG   = 4
    GAMMA_POS   = 0        # NE PAS pénaliser les vrais positifs
    FOCAL_GAMMA = 2.0

    # ─── Threshold ────────────────────────────────────────────────────────────
    THRESHOLD_BETA = 2.0

    # ─── Curriculum ───────────────────────────────────────────────────────────
    CURRICULUM_HARD_EPOCH = 10

    # ─── Misc ─────────────────────────────────────────────────────────────────
    DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"
    USE_AMP = True

    @classmethod
    def make_dirs(cls):
        os.makedirs(cls.OUTPUT_DIR, exist_ok=True)
        os.makedirs(cls.CACHE_DIR,  exist_ok=True)
