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

    # FIX #1: hop_length augmenté (256) pour éviter les artefacts de resize
    # et réduire la dimension temporelle → moins de padding nécessaire
    N_FFT      = 1024
    HOP_LENGTH = 256          # CHANGÉ: 128 → 256
    N_MELS     = 128
    F_MIN      = 50.0
    F_MAX      = 2000.0       # CHANGÉ: 8000 → 2000 Hz (sons respiratoires <2kHz)

    # FIX #2: MFCC réduit — le delta2 ajoute du bruit plus que du signal
    N_MFCC     = 40
    # SPEC_TIME recalculé: 16000*8 / 256 + 1 = 501
    SPEC_TIME  = 501          # CHANGÉ: 313 → 501

    # CQT supprimé du pipeline principal (trop lent, bénéfice marginal)
    # Gardé en config pour compatibilité backward
    N_CQT_BINS          = 84
    CQT_BINS_PER_OCTAVE = 12

    # ─── Dataset ──────────────────────────────────────────────────────────────
    CLASSES    = ["Normal", "Crackle", "Wheeze", "Both"]
    N_CLASSES  = 4
    CLASS_FREQ = [0.5286, 0.2703, 0.1284, 0.0727]

    # FIX #3: Oversampling plus agressif pour les classes rares
    # Both (7.4%) → ×8, Wheeze (14%) → ×5, Crackle → ×2
    OVERSAMPLE = {0: 1, 1: 2, 2: 5, 3: 8}  # CHANGÉ

    # ─── Model ────────────────────────────────────────────────────────────────
    D_MODEL        = 768
    DROPOUT        = 0.3       # CHANGÉ: 0.45 → 0.3 (moins agressif, le modèle underfitte)
    AST_PRETRAINED = "MIT/ast-finetuned-audioset-10-10-0.4593"

    # FIX #4: Architecture simplifiée — supprimer MFCC+CQT branches
    # On n'utilise que le MEL pour l'AST (qui attend des spectrogrammes mel)
    USE_MEL_ONLY = True       # NOUVEAU: plus simple et plus performant

    # ─── Training ─────────────────────────────────────────────────────────────
    SEED                = 42
    EPOCHS              = 80   # CHANGÉ: 50 → 80
    WARMUP_EPOCHS       = 3    # CHANGÉ: 5 → 3 (moins de warmup = plus de finetuning)
    EARLY_STOP_PATIENCE = 15   # CHANGÉ: 12 → 15
    BATCH_SIZE          = 16   # CHANGÉ: 8 → 16 (T4 peut gérer)
    GRAD_ACCUM          = 2    # CHANGÉ: 4 → 2 (batch effectif = 32)
    NUM_WORKERS         = 2

    # FIX #5: LR ajusté — backbone peut apprendre plus vite
    LR_BASE     = 3e-5         # CHANGÉ: 2e-5 → 3e-5
    LR_BACKBONE = 5e-6         # CHANGÉ: 3e-6 → 5e-6
    LR_WARMUP   = 1e-6
    WEIGHT_DECAY = 1e-4        # CHANGÉ: 2e-4 → 1e-4

    GRAD_CLIP = 1.0            # CHANGÉ: 0.5 → 1.0 (moins restrictif)

    # ─── Loss ─────────────────────────────────────────────────────────────────
    # FIX #6: SoftRecallLoss réactivée et pondérée correctement
    W_ASL         = 0.40       # CHANGÉ: 0.70 → 0.40
    W_CBFL        = 0.20       # CHANGÉ: 0.30 → 0.20
    W_PROTO       = 0.00
    W_SOFT_RECALL = 0.40       # CHANGÉ: 0.00 → 0.40 (clé pour augmenter recall)

    GAMMA_NEG   = 4
    GAMMA_POS   = 0
    FOCAL_GAMMA = 2.0

    # FIX #7: class weights fortement biaisés vers les classes rares
    # Normal=0.2, Crackle=1.0, Wheeze=2.0, Both=4.0
    RECALL_CLASS_WEIGHTS = (0.2, 1.0, 2.0, 4.0)  # NOUVEAU

    # ─── Threshold ────────────────────────────────────────────────────────────
    THRESHOLD_BETA = 2.0

    # ─── Augmentation ─────────────────────────────────────────────────────────
    # FIX #8: mixup inter-classe désactivé (introduit confusion)
    # Garder seulement intra-classe avec alpha plus faible
    MIXUP_PROB  = 0.4          # CHANGÉ: 0.3 → 0.4
    MIXUP_ALPHA = 0.2          # CHANGÉ: 0.4 → 0.2 (mélange plus doux)

    # ─── Curriculum supprimé ──────────────────────────────────────────────────
    # Le "curriculum" actuel ne fait rien de concret → supprimé

    # ─── Misc ─────────────────────────────────────────────────────────────────
    DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"
    USE_AMP = True

    @classmethod
    def make_dirs(cls):
        os.makedirs(cls.OUTPUT_DIR, exist_ok=True)
        os.makedirs(cls.CACHE_DIR,  exist_ok=True)
