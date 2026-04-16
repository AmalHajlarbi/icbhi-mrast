"""
dataset.py — Chargement ICBHI 2017 avec split patient correct
  - Lecture des fichiers .txt d'annotations (cycle-level)
  - Split officiel train/test basé sur patient_list_foldwise.txt
  - Oversampling configurable par classe
  - Augmentation audio + SpecAugment
  - Cache spectrogrammes pré-calculés
"""
 
import os
import glob
from typing import Dict, List, Optional, Tuple
 
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
 
from config import Config
from utils import annotation_to_label, compute_sample_weights
from preprocessing import (
    load_or_compute, MedicalAugmentation, SpecAugment, intraclass_mixup
)
import librosa
 
 
# ─── Parser annotations ICBHI ────────────────────────────────────────────────
 
def parse_icbhi(data_dir: str, split_file: str) -> Tuple[List[dict], List[dict]]:
    """
    Retourne (train_samples, test_samples).
    Chaque sample : {path, patient_id, start, end, label, split}
 
    Format annotations ICBHI (.txt) :
        <début_cycle> <fin_cycle> <crackle> <wheeze>
        ex : 0.036 1.115 0 0
 
    Format split file (patient_list_foldwise.txt) :
        <patient_id> <train|test>   (une ligne par patient)
    """
    # Lire le fichier de split patient
    patient_split: Dict[str, str] = {}
    if os.path.exists(split_file):
        with open(split_file) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    patient_split[parts[0]] = parts[1].lower()
    else:
        # Fallback : split 60/40 par patient si fichier absent
        print(f"[WARNING] split file not found at {split_file}. Using 60/40 fallback.")
        patient_split = {}
 
    train_samples: List[dict] = []
    test_samples:  List[dict] = []
 
    # Glob tous les fichiers .txt d'annotations
    txt_files = sorted(glob.glob(os.path.join(data_dir, "*.txt")))
    if len(txt_files) == 0:
        # Chercher dans les sous-dossiers
        txt_files = sorted(glob.glob(os.path.join(data_dir, "**", "*.txt"),
                                     recursive=True))
 
    for txt_path in txt_files:
        basename = os.path.splitext(os.path.basename(txt_path))[0]
 
        # Chercher le fichier audio correspondant (.wav ou .flac)
        wav_path = txt_path.replace(".txt", ".wav")
        if not os.path.exists(wav_path):
            wav_path = txt_path.replace(".txt", ".flac")
        if not os.path.exists(wav_path):
            continue
 
        # Extraire patient_id : premier champ numérique du nom de fichier
        # Format ICBHI : <patient_id>_<recording_index>_<...>.txt
        patient_id = basename.split("_")[0]
 
        # Déterminer le split
        if patient_split:
            split = patient_split.get(patient_id, "train")
        else:
            # Fallback déterministe basé sur patient_id hash
            split = "test" if (int(patient_id) % 5 == 0) else "train"
 
        # Lire les cycles annotés
        with open(txt_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 4:
                    continue
                try:
                    start   = float(parts[0])
                    end     = float(parts[1])
                    crackle = int(parts[2])
                    wheeze  = int(parts[3])
                except ValueError:
                    continue
 
                if end <= start:
                    continue
 
                label  = annotation_to_label(crackle, wheeze)
                sample = {
                    "path":       wav_path,
                    "patient_id": patient_id,
                    "start":      start,
                    "end":        end,
                    "label":      label,
                    "split":      split,
                    "basename":   basename,
                }
                if split == "train":
                    train_samples.append(sample)
                else:
                    test_samples.append(sample)
 
    print(f"[Dataset] Train: {len(train_samples)} cycles  "
          f"Test: {len(test_samples)} cycles")
    _print_class_dist("Train", train_samples)
    _print_class_dist("Test",  test_samples)
    return train_samples, test_samples
 
 
def _print_class_dist(split_name: str, samples: List[dict]) -> None:
    if not samples:
        return
    counts = np.bincount([s["label"] for s in samples], minlength=4)
    total  = len(samples)
    parts  = [f"{Config.CLASSES[i]}={counts[i]}({100*counts[i]/total:.1f}%)"
              for i in range(4)]
    print(f"  {split_name}: " + "  ".join(parts))
 
 
# ─── Oversampling des classes minoritaires ────────────────────────────────────
 
def oversample_minority(samples: List[dict],
                        oversample: Dict[int, int]) -> List[dict]:
    """
    Duplique les échantillons des classes minoritaires.
    oversample = {0:1, 1:2, 2:4, 3:6}
    """
    result = []
    for s in samples:
        mult = oversample.get(s["label"], 1)
        result.extend([s] * mult)
    return result
 
 
# ─── Dataset PyTorch ──────────────────────────────────────────────────────────
 
class ICBHIDataset(Dataset):
    """
    Dataset ICBHI 2017 avec :
    - Chargement audio à la volée (ou depuis cache)
    - Augmentation audio (MedicalAugmentation) + spectrale (SpecAugment)
    - Mixup intra-classe optionnel
    """
 
    def __init__(
        self,
        samples: List[dict],
        augment: bool = False,
        cache_dir: Optional[str] = None,
        mixup_prob: float = 0.3,
        mixup_alpha: float = 0.4,
    ):
        self.samples    = samples
        self.augment    = augment
        self.cache_dir  = cache_dir
        self.mixup_prob = mixup_prob
        self.mixup_alpha = mixup_alpha
 
        # Index par classe pour le mixup intra-classe
        self.class_indices: Dict[int, List[int]] = {c: [] for c in range(4)}
        for i, s in enumerate(samples):
            self.class_indices[s["label"]].append(i)
 
        self.audio_aug = MedicalAugmentation(p=0.6) if augment else None
        self.spec_aug  = SpecAugment(p=0.5) if augment else None
 
    def __len__(self) -> int:
        return len(self.samples)
 
    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], int]:
        s     = self.samples[idx]
        feats = self._load_sample(s)
        label = s["label"]
 
        # Mixup intra-classe (entraînement seulement)
        if self.augment and np.random.rand() < self.mixup_prob:
            candidates = self.class_indices[label]
            if len(candidates) > 1:
                partner_idx = np.random.choice(candidates)
                s2          = self.samples[partner_idx]
                feats2      = self._load_sample(s2)
                feats       = intraclass_mixup(feats, feats2, self.mixup_alpha)
 
        # SpecAugment sur Mel
        if self.spec_aug is not None:
            feats["mel"] = self.spec_aug(feats["mel"])
 
        return feats, label
 
    def _load_sample(self, s: dict) -> Dict[str, torch.Tensor]:
        """Charge et pré-process un échantillon (avec cache optionnel)."""
        if self.cache_dir:
            feats = load_or_compute(s["path"], s["start"], s["end"],
                                    self.cache_dir)
        else:
            duration = s["end"] - s["start"]
            audio, sr = librosa.load(s["path"],
                                     sr=Config.SAMPLE_RATE,
                                     offset=s["start"],
                                     duration=duration,
                                     mono=True)
            # Augmentation audio (sur signal brut)
            if self.audio_aug is not None:
                audio = self.audio_aug(audio)
            from preprocessing import extract_features
            feats = extract_features(audio, sr)
        return feats
 
 
# ─── DataLoaders factory ──────────────────────────────────────────────────────
 
def get_dataloaders(
    data_dir:   str = Config.DATA_DIR,
    split_file: str = Config.SPLIT_FILE,
    cache_dir:  Optional[str] = Config.CACHE_DIR,
    batch_size: int = Config.BATCH_SIZE,
    num_workers: int = Config.NUM_WORKERS,
    oversample: Dict[int, int] = Config.OVERSAMPLE,
    val_ratio:  float = 0.15,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Retourne (train_loader, val_loader, test_loader).
    Le val set est extrait du train set en respectant les patients
    (pas de fuite de données inter-patient).
    """
    train_s, test_s = parse_icbhi(data_dir, split_file)
 
    # Split val depuis train (par patient, pas par cycle)
    train_patients = sorted(set(s["patient_id"] for s in train_s))
    np.random.shuffle(train_patients)
    n_val = max(1, int(len(train_patients) * val_ratio))
    val_patients = set(train_patients[:n_val])
 
    val_s   = [s for s in train_s if s["patient_id"] in val_patients]
    train_s = [s for s in train_s if s["patient_id"] not in val_patients]
 
    print(f"[Split] Train={len(train_s)} | Val={len(val_s)} | Test={len(test_s)}")
 
    # Oversampling uniquement sur le train
    train_s_over = oversample_minority(train_s, oversample)
    print(f"[Oversample] Train after oversample: {len(train_s_over)}")
    _print_class_dist("Train (oversampled)", train_s_over)
 
    # Datasets
    train_ds = ICBHIDataset(train_s_over, augment=True,  cache_dir=cache_dir)
    val_ds   = ICBHIDataset(val_s,        augment=False, cache_dir=cache_dir)
    test_ds  = ICBHIDataset(test_s,       augment=False, cache_dir=cache_dir)
 
    # WeightedRandomSampler pour le train
    train_labels  = [s["label"] for s in train_s_over]
    sample_weights = compute_sample_weights(train_labels, {c: 1 for c in range(4)})
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )
 
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader, test_loader
 
