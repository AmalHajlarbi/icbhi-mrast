"""
dataset.py — Chargement ICBHI 2017 avec split patient correct
  BUGFIX : parseur universel du fichier split (gere tous les formats)

  Formats supportes du fichier patient_list_foldwise.txt :
    Format A — 1 colonne  : "101"       -> 101 = TEST (format vbookshelf Kaggle)
    Format B — 2 colonnes : "101 train" -> train/test explicite
    Format C — 2 colonnes : "101 4"     -> fold numerique (4=test, 0-3=train)
    Format D — ICBHI off. : "101_ train"-> basename complet + split
"""

import os
import re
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


# ─── Extraction patient_id ────────────────────────────────────────────────────

def _extract_patient_id(raw: str) -> str:
    """
    Extrait l'ID patient (3 chiffres) depuis une chaine quelconque.
    Exemples : "162_1b2_Ar_mc_AKGC417L" -> "162"
               "101"                    -> "101"
               "p101"                   -> "101"
    """
    match = re.search(r'(\d{3})', raw)
    if match:
        return match.group(1)
    return raw.split("_")[0].strip()


# ─── Parseur universel du fichier split ──────────────────────────────────────

def parse_split_file(split_file: str) -> Dict[str, str]:
    """
    Parseur universel. Retourne {patient_id: "train"|"test"}.

    FORMAT A (vbookshelf Kaggle - le plus courant) :
      Une ligne = un ID patient du TEST set (ex: "101")
      Les patients ABSENTS du fichier sont dans le TRAIN set.

    FORMAT B (explicite) :
      "101 train" ou "102 test"

    FORMAT C (folds numeriques) :
      "101 0"  -> train  |  "102 4"  -> test
    """
    patient_split: Dict[str, str] = {}

    if not os.path.exists(split_file):
        print(f"[WARNING] Fichier split non trouve : {split_file}")
        return {}

    with open(split_file, encoding="utf-8", errors="replace") as f:
        raw_lines = [l.strip() for l in f if l.strip()]

    if not raw_lines:
        print("[WARNING] Fichier split vide.")
        return {}

    # Detecter le nombre de colonnes
    col_counts = [len(l.split()) for l in raw_lines[:30]]
    max_cols   = max(col_counts)

    print(f"[Split] Fichier  : {os.path.basename(split_file)}")
    print(f"[Split] Lignes   : {len(raw_lines)} | Colonnes max : {max_cols}")
    print(f"[Split] Preview  : {raw_lines[0]!r}  ...  {raw_lines[-1]!r}")

    if max_cols == 1:
        # FORMAT A : chaque ligne = patient TEST
        print("[Split] Format A : liste des IDs TEST (1 colonne)")
        for line in raw_lines:
            pid = _extract_patient_id(line)
            if pid:
                patient_split[pid] = "test"
        n_test = len(patient_split)
        print(f"[Split] {n_test} patients TEST repertories (les autres = TRAIN)")

    else:
        # FORMAT B ou C
        second_tokens = []
        for l in raw_lines[:20]:
            parts = l.split()
            if len(parts) >= 2:
                second_tokens.append(parts[1])

        all_numeric = all(t.isdigit() for t in second_tokens) if second_tokens else False

        if all_numeric:
            # FORMAT C : fold numerique
            print("[Split] Format C : folds numeriques (4 = test)")
            for line in raw_lines:
                parts = line.split()
                if len(parts) < 2:
                    continue
                pid  = _extract_patient_id(parts[0])
                fold = int(parts[1])
                patient_split[pid] = "test" if fold == 4 else "train"
        else:
            # FORMAT B : train/test explicite
            print("[Split] Format B : train/test explicite")
            for line in raw_lines:
                parts = line.split()
                if len(parts) < 2:
                    continue
                pid   = _extract_patient_id(parts[0])
                label = parts[1].lower()
                if label in ("train", "test"):
                    patient_split[pid] = label

        tr = sum(1 for v in patient_split.values() if v == "train")
        te = sum(1 for v in patient_split.values() if v == "test")
        print(f"[Split] {tr} patients TRAIN | {te} patients TEST")

    return patient_split


# ─── Parser principal ICBHI ───────────────────────────────────────────────────

def parse_icbhi(data_dir: str, split_file: str) -> Tuple[List[dict], List[dict]]:
    """
    Retourne (train_samples, test_samples).
    Chaque sample : {path, patient_id, start, end, label, split, basename}
    """
    patient_split = parse_split_file(split_file)
    is_format_a   = len(patient_split) > 0 and all(
        v == "test" for v in patient_split.values()
    )
    use_fallback  = len(patient_split) == 0

    if use_fallback:
        print("[Split] Fallback : split 60/40 par modulo patient_id")

    train_samples: List[dict] = []
    test_samples:  List[dict] = []

    # Trouver les .txt
    txt_files = sorted(glob.glob(os.path.join(data_dir, "*.txt")))
    if not txt_files:
        txt_files = sorted(glob.glob(
            os.path.join(data_dir, "**", "*.txt"), recursive=True
        ))

    print(f"[Debug] Fichiers .txt trouves sur disque : {len(txt_files)}")
    if txt_files:
        print(f"[Debug] Exemple fichier : {os.path.basename(txt_files[0])}")

    skipped = 0
    for txt_path in txt_files:
        basename = os.path.splitext(os.path.basename(txt_path))[0]

        # Chercher l'audio
        wav_path = txt_path.replace(".txt", ".wav")
        if not os.path.exists(wav_path):
            wav_path = txt_path.replace(".txt", ".flac")
        if not os.path.exists(wav_path):
            skipped += 1
            continue

        patient_id = _extract_patient_id(basename)

        # Determiner le split
        if use_fallback:
            try:
                split = "test" if (int(patient_id) % 5 == 0) else "train"
            except ValueError:
                split = "train"
        elif is_format_a:
            # Format A : si l'ID est dans le dict -> TEST, sinon TRAIN
            split = patient_split.get(patient_id, "train")
        else:
            # Format B/C : le dict contient train ET test
            split = patient_split.get(patient_id, "train")

        # Lire les cycles
        try:
            with open(txt_path, encoding="utf-8", errors="replace") as f:
                ann_lines = f.readlines()
        except Exception:
            continue

        for line in ann_lines:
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

            if end <= start or (end - start) < 0.05:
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

    if skipped:
        print(f"[Debug] {skipped} fichiers .txt sans audio (ignores)")

    print(f"[Dataset] Final -> Train: {len(train_samples)} | Test: {len(test_samples)}")
    _print_class_dist("Train", train_samples)
    _print_class_dist("Test",  test_samples)

    if len(train_samples) + len(test_samples) == 0:
        raise RuntimeError(
            "Aucun cycle trouve !\n"
            f"  data_dir  = {data_dir}\n"
            f"  Contenu   = {txt_files[:3]}"
        )

    return train_samples, test_samples


def _print_class_dist(split_name: str, samples: List[dict]) -> None:
    if not samples:
        return
    counts = np.bincount([s["label"] for s in samples], minlength=4)
    total  = len(samples)
    parts  = [f"{Config.CLASSES[i]}={counts[i]}({100*counts[i]/total:.1f}%)"
              for i in range(4)]
    print(f"  {split_name}: " + "  ".join(parts))


# ─── Oversampling ─────────────────────────────────────────────────────────────

def oversample_minority(samples: List[dict],
                        oversample: Dict[int, int]) -> List[dict]:
    result = []
    for s in samples:
        mult = oversample.get(s["label"], 1)
        result.extend([s] * mult)
    return result


# ─── Dataset PyTorch ──────────────────────────────────────────────────────────

class ICBHIDataset(Dataset):

    def __init__(
        self,
        samples: List[dict],
        augment: bool = False,
        cache_dir: Optional[str] = None,
        mixup_prob: float = 0.3,
        mixup_alpha: float = 0.4,
    ):
        self.samples     = samples
        self.augment     = augment
        self.cache_dir   = cache_dir
        self.mixup_prob  = mixup_prob
        self.mixup_alpha = mixup_alpha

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

        if self.augment and np.random.rand() < self.mixup_prob:
            candidates = self.class_indices[label]
            if len(candidates) > 1:
                partner_idx = np.random.choice(candidates)
                feats2      = self._load_sample(self.samples[partner_idx])
                feats       = intraclass_mixup(feats, feats2, self.mixup_alpha)

        if self.spec_aug is not None:
            feats["mel"] = self.spec_aug(feats["mel"])

        return feats, label

    def _load_sample(self, s: dict) -> Dict[str, torch.Tensor]:
        if self.cache_dir:
            return load_or_compute(s["path"], s["start"], s["end"], self.cache_dir)
        duration = s["end"] - s["start"]
        audio, sr = librosa.load(
            s["path"], sr=Config.SAMPLE_RATE,
            offset=s["start"], duration=duration, mono=True
        )
        if self.audio_aug is not None:
            audio = self.audio_aug(audio)
        from preprocessing import extract_features
        return extract_features(audio, sr)


# ─── DataLoaders factory ──────────────────────────────────────────────────────

def get_dataloaders(
    data_dir:    str = Config.DATA_DIR,
    split_file:  str = Config.SPLIT_FILE,
    cache_dir:   Optional[str] = Config.CACHE_DIR,
    batch_size:  int = Config.BATCH_SIZE,
    num_workers: int = Config.NUM_WORKERS,
    oversample:  Dict[int, int] = Config.OVERSAMPLE,
    val_ratio:   float = Config.VAL_RATIO,
) -> Tuple[DataLoader, DataLoader, DataLoader]:

    train_s, test_s = parse_icbhi(data_dir, split_file)

    train_patients = sorted(set(s["patient_id"] for s in train_s))
    np.random.shuffle(train_patients)
    n_val        = max(1, int(len(train_patients) * val_ratio))
    val_patients = set(train_patients[:n_val])

    val_s   = [s for s in train_s if s["patient_id"] in val_patients]
    train_s = [s for s in train_s if s["patient_id"] not in val_patients]

    print(f"[DataLoaders] Train={len(train_s)} | Val={len(val_s)} | Test={len(test_s)}")

    train_s_over = oversample_minority(train_s, oversample)
    _print_class_dist("Train (oversampled)", train_s_over)

    train_ds = ICBHIDataset(train_s_over, augment=True,  cache_dir=cache_dir)
    val_ds   = ICBHIDataset(val_s,        augment=False, cache_dir=cache_dir)
    test_ds  = ICBHIDataset(test_s,       augment=False, cache_dir=cache_dir)

    sample_weights = compute_sample_weights(
        [s["label"] for s in train_s_over], {c: 1 for c in range(4)}
    )
    sampler = WeightedRandomSampler(
        weights=sample_weights, num_samples=len(sample_weights), replacement=True
    )

    return (
        DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                   num_workers=num_workers, pin_memory=True, drop_last=True),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                   num_workers=num_workers, pin_memory=True),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                   num_workers=num_workers, pin_memory=True),
    )
