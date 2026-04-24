"""
config.py v6 — Architecture AST simple (reproduire AST+SAM baseline)

DÉCISION : Abandonner MR-AST (trop complexe pour 4540 exemples).
Revenir à AST simple avec les mêmes paramètres que le papier de référence,
puis ajouter uniquement les améliorations prouvées.

ANALYSE DES RUNS PRÉCÉDENTS :
  Run 1 (MR-AST ASAM RHO=0.5)  : NaN epoch 7, overfitting
  Run 2 (MR-AST ASAM RHO=0.05) : Loss stagne à 3.1, Se=30%
  Run 3 (MR-AST ASAM RHO=0.15) : NaN epoch 13, Se=31%
  Run 4 (MR-AST AdamW)         : Se=42.6%, plafond epoch 14
  Run 5 (MR-AST AdamW v5)      : Se=42.4%, plafond epoch 36

  AST+SAM papier référence      : Se=68.31% ← architecture SIMPLE

CONCLUSION : Nos CNN branches + fusion + PAG ajoutent 4M params
  mais degradent les features AST pré-entraînées.
  L'AST ingère directement le Mel-spectrogram 2D : c'est ainsi qu'il a
  été pré-entraîné. Mettre un CNN devant modifie l'entrée et casse
  le transfert learning.
"""

import os
import torch


class Config:
    # ─── Paths ────────────────────────────────────────────────────────────────
    DATA_DIR   = "/kaggle/input/datasets/amalhajlarbi/icbhi-final-database/ICBHI_final_database"
    SPLIT_FILE = "/kaggle/input/datasets/amalhajlarbi/icbhi-final-database/ICBHI_challenge_train_test.txt"
    OUTPUT_DIR = "/kaggle/working/outputs"
    CACHE_DIR  = "/kaggle/working/cache"

    # ─── Audio — IDENTIQUE au papier AST+SAM ──────────────────────────────────
    SAMPLE_RATE  = 16000
    DURATION     = 8        # secondes, cyclic padding
    N_SAMPLES    = SAMPLE_RATE * DURATION

    # Mel-spectrogram : paramètres exacts du papier
    N_FFT        = 1024
    HOP_LENGTH   = 160      # papier utilise 160 (pas 128)
    N_MELS       = 128
    F_MIN        = 50.0
    F_MAX        = 8000.0

    # Dimensions de l'image d'entrée AST (hauteur × largeur en patches)
    # AST attend un Mel-spectrogram de forme (128, 800) à sr=16000
    # avec hop=160 : 8s × 16000/160 = 800 frames
    SPEC_TIME    = 800

    # ─── Dataset ──────────────────────────────────────────────────────────────
    CLASSES    = ["Normal", "Crackle", "Wheeze", "Both"]
    N_CLASSES  = 4
    CLASS_FREQ = [0.5286, 0.2703, 0.1284, 0.0727]

    # Pas d'oversampling physique : WeightedSampler fait le travail
    OVERSAMPLE = {0: 1, 1: 1, 2: 1, 3: 1}

    # Poids pour WeightedRandomSampler : exactement comme le papier AST+SAM
    # = inverse de la fréquence de classe
    SAMPLER_WEIGHTS = [
        1.0 / 0.5286,  # Normal  = 1.89
        1.0 / 0.2703,  # Crackle = 3.70
        1.0 / 0.1284,  # Wheeze  = 7.79
        1.0 / 0.0727,  # Both    = 13.76
    ]

    VAL_RATIO = 0.0   # évaluer sur test set officiel (comme AST+SAM)

    # ─── Model — AST simple sans branches CNN ─────────────────────────────────
    D_MODEL        = 768
    DROPOUT        = 0.1    # papier AST+SAM utilise dropout faible
    AST_PRETRAINED = "MIT/ast-finetuned-audioset-10-10-0.4593"

    # ─── Training — proche du papier AST+SAM ──────────────────────────────────
    SEED                = 42
    EPOCHS              = 30   # papier = 20 epochs, on prend 30 pour être sûr
    WARMUP_EPOCHS       = 3
    EARLY_STOP_PATIENCE = 8
    BATCH_SIZE          = 8    # IDENTIQUE au papier (pas 32)
    GRAD_ACCUM          = 1    # pas d'accumulation (batch=8 direct)
    NUM_WORKERS         = 2

    LR_BASE     = 1e-5    # identique au papier AST+SAM
    LR_BACKBONE = 1e-5    # même LR pour tout (papier ne différencie pas)
    LR_WARMUP   = 1e-6
    WEIGHT_DECAY = 1e-4

    USE_ASAM  = False
    GRAD_CLIP = 1.0    # clipping standard

    # ─── Loss — ASL seulement (simple et prouvée) ─────────────────────────────
    W_ASL         = 1.00   # loss unique : ASL
    W_CBFL        = 0.00
    W_PROTO       = 0.00
    W_SOFT_RECALL = 0.00

    GAMMA_NEG   = 4
    GAMMA_POS   = 0
    FOCAL_GAMMA = 2.0

    # ─── Threshold ────────────────────────────────────────────────────────────
    THRESHOLD_BETA    = 2.0
    BOTH_MAX_THRESHOLD = 0.35

    CURRICULUM_HARD_EPOCH = 999

    DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"
    USE_AMP = True

    @classmethod
    def make_dirs(cls):
        os.makedirs(cls.OUTPUT_DIR, exist_ok=True)
        os.makedirs(cls.CACHE_DIR,  exist_ok=True)
