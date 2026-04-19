"""
config.py — Hyperparamètres centralisés MR-AST ICBHI 2017
Compatible Kaggle GPU T4 (16 GB VRAM)
"""

import os
import torch


class Config:
    # ─── Paths ────────────────────────────────────────────────────────────────
    DATA_DIR   = "/kaggle/input/respiratory-sound-database/Respiratory_Sound_Database/Respiratory_Sound_Database/audio_and_txt_files"
    SPLIT_FILE = "/kaggle/input/respiratory-sound-database/Respiratory_Sound_Database/Respiratory_Sound_Database/patient_list_foldwise.txt"
    OUTPUT_DIR = "/kaggle/working/outputs"
    CACHE_DIR  = "/kaggle/working/cache"          # pre-computed spectrograms

    # ─── Audio ────────────────────────────────────────────────────────────────
    SAMPLE_RATE  = 16000                           # Hz — covers 0-8 kHz
    DURATION     = 8                               # seconds per segment
    N_SAMPLES    = SAMPLE_RATE * DURATION          # 128 000 samples

    # Mel-Spectrogram
    N_FFT        = 1024
    HOP_LENGTH   = 128
    N_MELS       = 128
    F_MIN        = 50.0                            # Hz
    F_MAX        = 8000.0                          # Hz

    # MFCC
    N_MFCC       = 40

    # CQT (Constant-Q Transform)
    # BUGFIX: 96 -> fmax=8372Hz > nyquist=8000Hz (sr=16000) -> ParameterError
    # Safe formula: fmax = fmin_C1(32.7Hz) * 2^(n_bins/12)
    # n_bins=84 -> fmax=4186Hz (safe)  |  n_bins=96 -> fmax=8372Hz (INVALID)
    N_CQT_BINS   = 84
    CQT_BINS_PER_OCTAVE = 12

    # Target spectrogram width after resize (time axis)
    SPEC_TIME    = 313                             # ~8s at hop=128, sr=16000

    # ─── Dataset ──────────────────────────────────────────────────────────────
    CLASSES      = ["Normal", "Crackle", "Wheeze", "Both"]
    N_CLASSES    = 4
    # Empirical frequencies on ICBHI official split (train set)
    CLASS_FREQ   = [0.5286, 0.2703, 0.1284, 0.0727]
    # Official test fold index
    TEST_FOLD    = "test"

    # ─── Model ────────────────────────────────────────────────────────────────
    D_MODEL      = 768
    DROPOUT      = 0.30
    # AST pretrained from HuggingFace (MIT/ast-finetuned-audioset-10-10-0.4593)
    AST_PRETRAINED = "MIT/ast-finetuned-audioset-10-10-0.4593"

    # ─── Training ─────────────────────────────────────────────────────────────
    SEED         = 42
    EPOCHS       = 40
    WARMUP_EPOCHS = 4
    BATCH_SIZE   = 8                               # fits T4 16 GB
    GRAD_ACCUM   = 4                               # effective batch = 32
    NUM_WORKERS  = 2

    # Optimizer
    LR_BASE      = 5e-5
    LR_WARMUP    = 1e-6
    LR_BACKBONE  = 5e-6                            # lower LR for pretrained backbone
    WEIGHT_DECAY = 1e-4

    # ASAM
    RHO_ASAM     = 0.5
    ETA_ASAM     = 0.01

    # Loss weights
    W_ASL        = 0.50
    W_CBFL       = 0.30
    W_PROTO      = 0.20
    GAMMA_NEG    = 4                               # ASL negative focusing
    FOCAL_GAMMA  = 2.0                             # CBFL focusing

    # Oversampling multipliers for minority classes
    OVERSAMPLE   = {0: 1, 1: 2, 2: 4, 3: 6}       # Normal, Crackle, Wheeze, Both

    # Threshold optimisation
    THRESHOLD_BETA = 2.0                           # F-beta (beta=2 → recall-focused)

    # Curriculum learning switch epoch
    CURRICULUM_HARD_EPOCH = 10

    # ─── Misc ─────────────────────────────────────────────────────────────────
    DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
    USE_AMP      = True                            # automatic mixed precision
    SAVE_BEST_BY = "recall"                        # "recall" | "icbhi"

    @classmethod
    def make_dirs(cls):
        os.makedirs(cls.OUTPUT_DIR, exist_ok=True)
        os.makedirs(cls.CACHE_DIR,  exist_ok=True)
