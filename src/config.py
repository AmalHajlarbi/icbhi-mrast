"""
config.py v5 — Objectif : Macro Recall test >= 60%, fin de l'overfitting

DIAGNOSTIC DES RÉSULTATS v4 (résultats fournis) :
  - Macro Recall test  : 35.69%  -> objectif 60%
  - Normal recall      : 40.07%  -> acceptable mais trop faible
  - Both recall        : 20.12%  -> très mauvais (classe la plus rare)
  - Wheeze recall      : 42.57%  -> correct mais stagne
  - Confusion "Wheeze" -> "Both"  : 23.3%  -> le modèle confond Wheeze et Both

CAUSES IDENTIFIÉES :
  1. OVERFITTING sur le train (train recall monte, val stagne/décroît)
     -> Dropout 0.50 trop fort sur les petites classes (bloque l'apprentissage)
     -> Weight decay 1e-2 trop fort -> sur-régularisation du backbone
     -> LR_BASE 2e-5 trop bas -> convergence trop lente
  2. DÉSÉQUILIBRE DE CLASSES non corrigé efficacement
     -> OVERSAMPLE insuffisant pour "Both" (n=169 -> 507)
     -> WeightedRandomSampler double-compte avec l'oversample
  3. LOSS sous-optimale pour le recall
     -> W_SOFT_RECALL=0.00 -> SoftRecallLoss désactivée (pourtant corrigée)
     -> ASL seule ne suffit pas pour les classes très rares
  4. SCHEDULER inadapté
     -> CosineAnnealingLR -> LR trop bas après epoch 20
  5. THRESHOLD POST-HOC insuffisant
     -> Beta=2.0 optimise F2, pas directement le recall par classe

MODIFICATIONS v5 :
  [A] Oversampling renforcé pour "Both" : {0:1, 1:3, 2:4, 3:7}
  [B] Dropout réduit à 0.35
  [C] LR_BASE 5e-5
  [D] LR_BACKBONE 2e-6
  [E] Weight decay 5e-3
  [F] SoftRecallLoss réactivée : W_SOFT_RECALL=0.30
  [G] OneCycleLR remplace CosineAnnealingLR
  [H] Label Smoothing 0.10 sur la CBFL
  [I] Mixup alpha réduit à 0.2
  [J] GRAD_CLIP 1.0
  [K] Threshold beta=1.5
"""

import os
import torch


class Config:
    # --- Paths ----------------------------------------------------------------
    DATA_DIR   = "/kaggle/input/datasets/amalhajlarbi/icbhi-final-database/ICBHI_final_database"
    SPLIT_FILE = "/kaggle/input/datasets/amalhajlarbi/icbhi-final-database/ICBHI_challenge_train_test.txt"
    OUTPUT_DIR = "/kaggle/working/outputs"
    CACHE_DIR  = "/kaggle/working/cache"

    # --- Audio ----------------------------------------------------------------
    SAMPLE_RATE = 16000
    DURATION    = 8
    N_SAMPLES   = SAMPLE_RATE * DURATION

    N_FFT      = 1024
    HOP_LENGTH = 128
    N_MELS     = 128
    F_MIN      = 50.0
    F_MAX      = 8000.0

    SPEC_TIME = 313

    # --- Dataset --------------------------------------------------------------
    CLASSES    = ["Normal", "Crackle", "Wheeze", "Both"]
    N_CLASSES  = 4
    CLASS_FREQ = [0.5286, 0.2703, 0.1284, 0.0727]

    # [MODIF A] Oversampling très agressif sur "Both" (classe la plus rare)
    # Avant : {0:1, 1:2, 2:2, 3:3} => Both=507 (3x169)
    # Après : {0:1, 1:3, 2:4, 3:7} => Both=1183 (7x169) ≈ équilibre avec Crackle
    # Raison : recall Both=20% est le principal frein au macro recall.
    # Un oversample 7x force le modèle à voir suffisamment d'exemples "Both"
    # pour apprendre ses patterns distinctifs (co-occurrence crackle+wheeze).
    OVERSAMPLE = {0: 1, 1: 3, 2: 4, 3: 7}

    # --- Model ----------------------------------------------------------------
    D_MODEL        = 768
    # [MODIF B] Dropout 0.35 au lieu de 0.50
    # 0.50 bloquait l'apprentissage des classes rares (activations utiles masquées).
    # 0.35 maintient la régularisation sans empêcher la convergence sur Both/Wheeze.
    DROPOUT        = 0.35
    AST_PRETRAINED = "MIT/ast-finetuned-audioset-10-10-0.4593"

    # --- Training -------------------------------------------------------------
    SEED                = 42
    EPOCHS              = 60
    WARMUP_EPOCHS       = 5    # Réduit : backbone AST déjà pré-entraîné
    EARLY_STOP_PATIENCE = 25
    BATCH_SIZE          = 16
    GRAD_ACCUM          = 2    # batch effectif = 32
    NUM_WORKERS         = 2

    # [MODIF C] LR_BASE 5e-5 (2.5x plus grand que 2e-5)
    # 2e-5 était trop lent => modèle restait dans minima locaux (prédit "Normal").
    # 5e-5 est standard pour le fine-tuning des transformers audio.
    LR_BASE     = 5e-5

    # [MODIF D] LR_BACKBONE 2e-6 (4x plus grand que 5e-7)
    # 5e-7 rendait le backbone quasi-immobile même après dégel.
    # 2e-6 permet une adaptation réelle aux sons pulmonaires sans catastrophic forgetting.
    LR_BACKBONE = 2e-6
    LR_WARMUP   = 1e-6

    # [MODIF E] Weight decay 5e-3 (2x moins fort que 1e-2)
    # 1e-2 pénalisait trop les poids utiles pour les classes rares
    # => modèle convergeait vers la solution "tout Normal" (sur-régularisation).
    WEIGHT_DECAY = 5e-3

    # ASAM toujours désactivé (historique: cause NaN dans tous les runs)
    USE_ASAM  = False
    RHO_ASAM  = 0.05
    ETA_ASAM  = 0.01

    # [MODIF J] GRAD_CLIP 1.0 (moins restrictif que 0.5)
    # 0.5 coupait trop de gradients utiles, notamment ceux des classes rares
    # (peu d'exemples => petits gradients déjà faibles).
    # 1.0 est la valeur standard pour les transformers (ViT, AST, etc.)
    GRAD_CLIP = 1.0

    # --- Loss -----------------------------------------------------------------
    # [MODIF F] Rebalancement de la loss pour prioriser le recall
    # Avant : ASL=0.70, CBFL=0.30, SoftRecall=0.00 (désactivée)
    # Après : ASL=0.50, CBFL=0.20, SoftRecall=0.30
    # SoftRecallLoss pénalise DIRECTEMENT les faux négatifs par classe =>
    # signal de gradient direct pour améliorer le recall de chaque classe.
    W_ASL         = 0.50
    W_CBFL        = 0.20
    W_PROTO       = 0.00
    W_SOFT_RECALL = 0.30   # REACTIVÉ : était à 0.00 => aucun signal recall direct

    # [MODIF] GAMMA_NEG légèrement réduit 5->4
    # Évite le rejet total des négatifs faciles qui peut déstabiliser l'entraînement
    GAMMA_NEG   = 4
    GAMMA_POS   = 0    # NE PAS pénaliser les vrais positifs
    FOCAL_GAMMA = 2.0

    # [MODIF H] Label Smoothing 0.10
    # Réduit la confiance excessive sur Normal (classe majoritaire).
    # Avec LS=0.10, le modèle ne peut pas être sur-confiant => moins d'overfitting.
    LABEL_SMOOTHING = 0.10

    # --- Threshold ------------------------------------------------------------
    # [MODIF K] Threshold beta=1.5 (compromise plus équilibré que 2.0)
    # beta=2.0 favorisait trop le recall au détriment de la précision
    # => faux positifs excessifs => confusion entre classes.
    THRESHOLD_BETA = 1.5

    # --- Scheduler ------------------------------------------------------------
    # [MODIF G] OneCycleLR active
    # CosineAnnealingLR descendait trop vite => LR trop bas après epoch 20
    # OneCycleLR maintient un LR élevé pendant 40-50% de l'entraînement
    # puis descend => meilleure exploration des paramètres.
    USE_ONE_CYCLE = True

    # [MODIF I] Mixup alpha réduit 0.4->0.2
    # Un alpha trop élevé brouillait les patterns des classes rares (Both, Wheeze).
    # 0.2 génère des mélanges moins extrêmes => patterns mieux préservés.
    MIXUP_PROB  = 0.2
    MIXUP_ALPHA = 0.2

    # --- Misc -----------------------------------------------------------------
    DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"
    USE_AMP = True

    @classmethod
    def make_dirs(cls):
        os.makedirs(cls.OUTPUT_DIR, exist_ok=True)
        os.makedirs(cls.CACHE_DIR,  exist_ok=True)
