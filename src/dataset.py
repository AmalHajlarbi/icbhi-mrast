"""
dataset.py v5
CHANGEMENTS v5 :
  [C2] WeightedSampler par poids de classe (sans duplication physique)
  [C3] Augmentation plus agressive sur Both et Wheeze
  [C1] val_ratio=0.0 supporté → get_dataloaders retourne test_loader en val
"""

import os, re, glob
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from config import Config
from utils import annotation_to_label, compute_sample_weights
from preprocessing import load_or_compute, MedicalAugmentation, SpecAugment, intraclass_mixup
import librosa


def _extract_patient_id(raw: str) -> str:
    match = re.search(r'(\d{3})', raw)
    return match.group(1) if match else raw.split("_")[0].strip()


def parse_split_file(split_file: str) -> Dict[str, str]:
    patient_split: Dict[str, str] = {}
    if not os.path.exists(split_file):
        print(f"[WARNING] Fichier split non trouve : {split_file}")
        return {}
    with open(split_file, encoding="utf-8", errors="replace") as f:
        raw_lines = [l.strip() for l in f if l.strip()]
    if not raw_lines:
        return {}
    col_counts = [len(l.split()) for l in raw_lines[:30]]
    max_cols   = max(col_counts)
    print(f"[Split] Fichier  : {os.path.basename(split_file)}")
    print(f"[Split] Lignes   : {len(raw_lines)} | Colonnes max : {max_cols}")
    print(f"[Split] Preview  : {raw_lines[0]!r}  ...  {raw_lines[-1]!r}")
    if max_cols == 1:
        print("[Split] Format A : liste des IDs TEST (1 colonne)")
        for line in raw_lines:
            pid = _extract_patient_id(line)
            if pid:
                patient_split[pid] = "test"
        print(f"[Split] {len(patient_split)} patients TEST repertories")
    else:
        second_tokens = [l.split()[1] for l in raw_lines[:20] if len(l.split())>=2]
        all_numeric   = all(t.isdigit() for t in second_tokens) if second_tokens else False
        if all_numeric:
            print("[Split] Format C : folds numeriques (4 = test)")
            for line in raw_lines:
                parts = line.split()
                if len(parts) < 2: continue
                patient_split[_extract_patient_id(parts[0])] = "test" if int(parts[1])==4 else "train"
        else:
            print("[Split] Format B : train/test explicite")
            for line in raw_lines:
                parts = line.split()
                if len(parts) < 2: continue
                pid, label = _extract_patient_id(parts[0]), parts[1].lower()
                if label in ("train","test"):
                    patient_split[pid] = label
        tr = sum(1 for v in patient_split.values() if v=="train")
        te = sum(1 for v in patient_split.values() if v=="test")
        print(f"[Split] {tr} patients TRAIN | {te} patients TEST")
    return patient_split


def parse_icbhi(data_dir: str, split_file: str) -> Tuple[List[dict], List[dict]]:
    patient_split = parse_split_file(split_file)
    is_format_a   = len(patient_split) > 0 and all(v=="test" for v in patient_split.values())
    use_fallback  = len(patient_split) == 0
    if use_fallback:
        print("[Split] Fallback : split 60/40 par modulo patient_id")
    train_samples, test_samples = [], []
    txt_files = sorted(glob.glob(os.path.join(data_dir, "*.txt")))
    if not txt_files:
        txt_files = sorted(glob.glob(os.path.join(data_dir,"**","*.txt"), recursive=True))
    print(f"[Debug] Fichiers .txt trouves sur disque : {len(txt_files)}")
    if txt_files:
        print(f"[Debug] Exemple fichier : {os.path.basename(txt_files[0])}")
    skipped = 0
    for txt_path in txt_files:
        basename = os.path.splitext(os.path.basename(txt_path))[0]
        wav_path = txt_path.replace(".txt",".wav")
        if not os.path.exists(wav_path):
            wav_path = txt_path.replace(".txt",".flac")
        if not os.path.exists(wav_path):
            skipped += 1; continue
        patient_id = _extract_patient_id(basename)
        if use_fallback:
            try: split = "test" if (int(patient_id)%5==0) else "train"
            except ValueError: split = "train"
        else:
            split = patient_split.get(patient_id, "train")
        try:
            with open(txt_path, encoding="utf-8", errors="replace") as f:
                ann_lines = f.readlines()
        except Exception:
            continue
        for line in ann_lines:
            parts = line.strip().split()
            if len(parts) < 4: continue
            try:
                start,end,crackle,wheeze = float(parts[0]),float(parts[1]),int(parts[2]),int(parts[3])
            except ValueError:
                continue
            if end<=start or (end-start)<0.05: continue
            label  = annotation_to_label(crackle, wheeze)
            sample = {"path":wav_path,"patient_id":patient_id,"start":start,
                      "end":end,"label":label,"split":split,"basename":basename}
            (train_samples if split=="train" else test_samples).append(sample)
    if skipped:
        print(f"[Debug] {skipped} fichiers .txt sans audio (ignores)")
    print(f"[Dataset] Final -> Train: {len(train_samples)} | Test: {len(test_samples)}")
    _print_class_dist("Train", train_samples)
    _print_class_dist("Test",  test_samples)
    if not train_samples and not test_samples:
        raise RuntimeError(f"Aucun cycle trouve ! data_dir={data_dir}")
    return train_samples, test_samples


def _print_class_dist(split_name, samples):
    if not samples: return
    counts = np.bincount([s["label"] for s in samples], minlength=4)
    total  = len(samples)
    parts  = [f"{Config.CLASSES[i]}={counts[i]}({100*counts[i]/total:.1f}%)" for i in range(4)]
    print(f"  {split_name}: " + "  ".join(parts))


def oversample_minority(samples, oversample):
    result = []
    for s in samples:
        result.extend([s] * oversample.get(s["label"],1))
    return result


# ─── Dataset ──────────────────────────────────────────────────────────────────

class ICBHIDataset(Dataset):
    """
    [C3] Augmentation adaptative : plus forte pour les classes rares.
    Both (label=3) et Wheeze (label=2) : p_aug=0.90
    Normal (label=0) et Crackle (label=1) : p_aug=0.50
    """

    def __init__(self, samples, augment=False, cache_dir=None,
                 mixup_prob=0.3, mixup_alpha=0.4):
        self.samples     = samples
        self.augment     = augment
        self.cache_dir   = cache_dir
        self.mixup_prob  = mixup_prob
        self.mixup_alpha = mixup_alpha

        self.class_indices = {c:[] for c in range(4)}
        for i, s in enumerate(samples):
            self.class_indices[s["label"]].append(i)

        # [C3] Augmenteurs par classe : p plus élevé pour Wheeze/Both
        if augment:
            self.aug_by_class = {
                0: MedicalAugmentation(p=0.40),  # Normal : peu augmenté
                1: MedicalAugmentation(p=0.55),  # Crackle
                2: MedicalAugmentation(p=0.85),  # Wheeze : fort
                3: MedicalAugmentation(p=0.90),  # Both : très fort
            }
        else:
            self.aug_by_class = None

        self.spec_aug = SpecAugment(p=0.5) if augment else None

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        s     = self.samples[idx]
        feats = self._load_sample(s)
        label = s["label"]

        # Mixup intra-classe (plus fort pour Both : alpha=0.6)
        if self.augment and np.random.rand() < self.mixup_prob:
            candidates = self.class_indices[label]
            if len(candidates) > 1:
                alpha  = 0.6 if label == 3 else 0.4  # Both : mixup plus fort
                idx2   = np.random.choice(candidates)
                feats2 = self._load_sample(self.samples[idx2])
                feats  = intraclass_mixup(feats, feats2, alpha)

        if self.spec_aug is not None:
            feats["mel"] = self.spec_aug(feats["mel"])

        return feats, label

    def _load_sample(self, s):
        if self.cache_dir:
            return load_or_compute(s["path"], s["start"], s["end"], self.cache_dir)
        duration = s["end"] - s["start"]
        audio, sr = librosa.load(s["path"], sr=Config.SAMPLE_RATE,
                                 offset=s["start"], duration=duration, mono=True)
        # [C3] Augmentation selon la classe
        if self.aug_by_class is not None:
            audio = self.aug_by_class[s["label"]](audio)
        from preprocessing import extract_features
        return extract_features(audio, sr)


# ─── DataLoaders factory ──────────────────────────────────────────────────────

def get_dataloaders(
    data_dir=Config.DATA_DIR, split_file=Config.SPLIT_FILE,
    cache_dir=Config.CACHE_DIR, batch_size=Config.BATCH_SIZE,
    num_workers=Config.NUM_WORKERS, oversample=Config.OVERSAMPLE,
    val_ratio=Config.VAL_RATIO,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    [C1] Si val_ratio=0.0 : pas de val set séparé.
         On retourne test_loader comme val_loader (protocole AST+SAM).
         
    [C2] WeightedRandomSampler avec poids par classe (sans duplication).
         Poids = Config.SAMPLER_WEIGHTS = [1.0, 1.96, 4.12, 7.27]
    """
    train_s, test_s = parse_icbhi(data_dir, split_file)

    # [C1] Gestion val set
    if val_ratio > 0.0:
        train_patients = sorted(set(s["patient_id"] for s in train_s))
        np.random.shuffle(train_patients)
        n_val        = max(1, int(len(train_patients) * val_ratio))
        val_patients = set(train_patients[:n_val])
        val_s   = [s for s in train_s if s["patient_id"] in val_patients]
        train_s = [s for s in train_s if s["patient_id"] not in val_patients]
        print(f"[DataLoaders] Train={len(train_s)} | Val={len(val_s)} | Test={len(test_s)}")
    else:
        val_s = []
        print(f"[DataLoaders] Train={len(train_s)} | Val=TEST | Test={len(test_s)}")

    # [C2] Oversampling physique minimal (tous ×1 par défaut en v5)
    train_s_final = oversample_minority(train_s, oversample)
    _print_class_dist("Train (final)", train_s_final)

    train_ds = ICBHIDataset(train_s_final, augment=True,  cache_dir=cache_dir)
    test_ds  = ICBHIDataset(test_s,        augment=False, cache_dir=cache_dir)

    # [C2] WeightedRandomSampler avec poids de classe explicites
    sw = Config.SAMPLER_WEIGHTS
    sample_weights = [sw[s["label"]] for s in train_s_final]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    print(f"[Sampler] Poids par classe : Normal={sw[0]:.1f}x | Crackle={sw[1]:.2f}x | "
          f"Wheeze={sw[2]:.2f}x | Both={sw[3]:.2f}x")

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                              num_workers=num_workers, pin_memory=True, drop_last=True)
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    # [C1] val_loader = test_loader si val_ratio=0
    if val_ratio > 0.0:
        val_ds     = ICBHIDataset(val_s, augment=False, cache_dir=cache_dir)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                                num_workers=num_workers, pin_memory=True)
    else:
        val_loader = test_loader   # évaluation sur test set (comme AST+SAM)

    return train_loader, val_loader, test_loader
