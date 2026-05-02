import torch
import os

class Config:
    # --- Chemins des données ---
    DATA_DIR = "/kaggle/input/datasets/amalhajlarbi/icbhi-final-database/ICBHI_final_database"
    SPLIT_FILE = "/kaggle/input/datasets/amalhajlarbi/icbhi-final-database/ICBHI_challenge_train_test.txt"
    OUTPUT_DIR = "/kaggle/working/outputs"
    
    # --- Paramètres Audio ---
    SAMPLE_RATE = 16000
    DURATION = 8         # Durée fixe pour capturer plusieurs cycles respiratoires
    N_MELS = 128         # Résolution fréquentielle standard pour AST[cite: 2]
    N_FFT = 1024
    HOP_LENGTH = 512
    
    # --- Architecture Modèle ---
    N_CLASSES = 4
    CLASSES = ["Normal", "Crackle", "Wheeze", "Both"]
    AST_PRETRAINED = "MIT/ast-finetuned-audioset-10-10-0.4593"
    D_MODEL = 768        # Dimension de sortie de l'AST (Backbone)[cite: 2]
    HIDDEN_LSTM = 256    # Dimension cachée du Bi-LSTM
    NUM_LSTM_LAYERS = 2  # Profondeur pour capturer des motifs temporels complexes[cite: 1]
    
    # --- Optimisation du Recall (v5) ---
    # Le dropout à 0.35 évite de masquer les caractéristiques des classes rares[cite: 1]
    DROPOUT = 0.35       
    
    # --- Hyperparamètres d'Entraînement ---
    BATCH_SIZE = 16      # Taille réduite pour compenser la mémoire du LSTM
    EPOCHS = 50
    
    # Stratégie de Learning Rate Différencié[cite: 1] :
    # On gèle ou on entraîne très lentement le backbone pour ne pas perdre le pré-apprentissage.
    LR_BACKBONE = 1e-6   # Très faible pour l'AST
    LR_BASE = 1e-3       # Plus élevé pour le LSTM et le Classifier
    
    WEIGHT_DECAY = 1e-4
    USE_AMP = True       # Utilisation du Mixed Precision pour accélérer l'entraînement
    
    # --- Hardware ---
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    SEED = 42

    @classmethod
    def prepare(cls):
        """Crée le dossier de sortie s'il n'existe pas."""
        os.makedirs(cls.OUTPUT_DIR, exist_ok=True)
