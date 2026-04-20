"""
config.py v2 — corrections post-analyse logs Kaggle
Problèmes corrigés :
  1. SoftRecall=0.0 -> retiré de la loss
  2. Overfitting massif -> Dropout 0.30->0.45, WeightDecay 1e-4->2e-4
  3. Normal dominant -> LR_BACKBONE 2e-6->5e-7 (backbone se souvient mieux)
  4. AMP désactivé dans vos logs -> réactivé
Modifications prioritaires :
  1. Sécurité anti-nan : LR réduit et RHO_ASAM abaissé.
  2. Convergence : Warmup allongé à 10 epochs.
  3. Oversampling : Ajusté pour ne pas saturer sur la classe "Both".
"""

import os
import torch


class Config:
    # ─── Paths ────────────────────────────────────────────────────────────────
    DATA_DIR    = "/kaggle/input/datasets/amalhajlarbi/icbhi-final-database/ICBHI_final_database"
    SPLIT_FILE  = "/kaggle/input/datasets/amalhajlarbi/icbhi-final-database/ICBHI_challenge_train_test.txt"
    OUTPUT_DIR  = "/kaggle/working/outputs"
    CACHE_DIR   = "/kaggle/working/cache"

    # ─── Audio ────────────────────────────────────────────────────────────────
    SAMPLE_RATE = 16000
    DURATION    = 8
    N_SAMPLES   = SAMPLE_RATE * DURATION

    N_FFT       = 1024
    HOP_LENGTH  = 128
    N_MELS      = 128
    F_MIN       = 50.0
    F_MAX       = 8000.0
    N_MFCC      = 40

    # BUGFIX: 84 bins (96 dépassait nyquist à sr=16000)
    N_CQT_BINS          = 84
    CQT_BINS_PER_OCTAVE = 12
    SPEC_TIME           = 313

    # ─── Dataset ──────────────────────────────────────────────────────────────
    CLASSES    = ["Normal", "Crackle", "Wheeze", "Both"]
    N_CLASSES  = 4
    CLASS_FREQ = [0.5286, 0.2703, 0.1284, 0.0727]

    # v1={0:1,1:3,2:6,3:10} trop agressif -> overfitting
    # v2 réduit pour meilleure généralisation
    OVERSAMPLE = {0: 1, 1: 2, 2: 4, 3: 6}  # à tester : OVERSAMPLE = {0: 1, 1: 3, 2: 5, 3: 7}

    # ─── Model ────────────────────────────────────────────────────────────────
    D_MODEL        = 768
    DROPOUT        =  0.45 #0.40         # v1=0.30 -> overfitting massif observé
    AST_PRETRAINED = "MIT/ast-finetuned-audioset-10-10-0.4593"

    # ─── Training ─────────────────────────────────────────────────────────────
    SEED                = 42
    EPOCHS              = 30 #60
    WARMUP_EPOCHS       = 5 #2    # On passe à 10 epochs pour que le modèle s'adapte aux bruits avant d'accélérer
    EARLY_STOP_PATIENCE = 10        # v1=12 trop permissif
    BATCH_SIZE          = 8
    GRAD_ACCUM          = 4  #4
    NUM_WORKERS         = 2

    # RÉDUCTION DU LR POUR ÉVITER LES 'nan'
    LR_BASE     = 1e-5  #1e-5             # Divisé par 3 par rapport à ton run nan
    LR_BACKBONE = 3e-6 #1e-6             # Un peu plus haut que 5e-7 pour que l'AST bouge enfin
    LR_WARMUP   = 1e-6 #1e-7
    WEIGHT_DECAY = 4e-4 #5e-4            # Augmenté pour lutter contre l'overfitting

    # ASAM STABILISÉ
    RHO_ASAM    = 0.05 #0.15             # CRITIQUE: 0.5 était trop haut et a causé le nan
    ETA_ASAM    = 0.01
  
    USE_ASAM  = False 
  
    # ─── Loss v2.1 (Focus Recall) ─────────────────────────────────────────────
    W_ASL        = 0.60      #0.60      # Focus sur les classes difficiles
    W_CBFL       = 0.40      #0.40
    W_PROTO      = 0.00
    W_SOFT_RECALL = 0.00

    # Paramètres ASL robustes
    GAMMA_NEG    = 4
    GAMMA_POS    = 1    # Mis à 1 pour donner un petit boost aux positifs
    FOCAL_GAMMA  = 2.0

    # ─── Threshold ────────────────────────────────────────────────────────────
    THRESHOLD_BETA = 2.0

    # ─── Curriculum ───────────────────────────────────────────────────────────
    # Commencer les exemples durs après le warmup
    CURRICULUM_HARD_EPOCH = 10 #10

    # ─── Misc ─────────────────────────────────────────────────────────────────
    DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"
    USE_AMP = True                 # v1 logs montrent AMP=False -> réactivé

    @classmethod
    def make_dirs(cls):
        os.makedirs(cls.OUTPUT_DIR, exist_ok=True)
        os.makedirs(cls.CACHE_DIR,  exist_ok=True)
