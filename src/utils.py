"""
utils.py — Helpers partagés : seed, logging, checkpoint, métriques rapides
"""
 
import os
import random
import json
import logging
from typing import Dict, List, Optional
 
import numpy as np
import torch
 
 
# ─── Reproductibilité ─────────────────────────────────────────────────────────
 
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
 
 
# ─── Logger ───────────────────────────────────────────────────────────────────
 
def get_logger(name: str = "icbhi", log_file: Optional[str] = None) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("[%(asctime)s %(levelname)s] %(message)s",
                            datefmt="%H:%M:%S")
    if not logger.handlers:
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(sh)
        if log_file:
            fh = logging.FileHandler(log_file)
            fh.setFormatter(fmt)
            logger.addHandler(fh)
    return logger
 
 
# ─── Checkpoint ───────────────────────────────────────────────────────────────
 
def save_checkpoint(state: dict, path: str) -> None:
    torch.save(state, path)
 
 
def load_checkpoint(path: str, model: torch.nn.Module,
                    optimizer=None) -> dict:
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    return ckpt
 
 
# ─── Cyclic Padding ───────────────────────────────────────────────────────────
 
def cyclic_pad(audio: np.ndarray, target_len: int) -> np.ndarray:
    """Pad or truncate audio to target_len using cyclic repetition."""
    if len(audio) == 0:
        return np.zeros(target_len, dtype=np.float32)
    if len(audio) >= target_len:
        return audio[:target_len]
    reps = int(np.ceil(target_len / len(audio)))
    return np.tile(audio, reps)[:target_len]
 
 
# ─── Label helpers ────────────────────────────────────────────────────────────
 
def annotation_to_label(crackle: int, wheeze: int) -> int:
    """Convert (crackle, wheeze) binary flags to class index."""
    if crackle == 0 and wheeze == 0:
        return 0   # Normal
    elif crackle == 1 and wheeze == 0:
        return 1   # Crackle
    elif crackle == 0 and wheeze == 1:
        return 2   # Wheeze
    else:
        return 3   # Both
 
 
# ─── JSON helpers ─────────────────────────────────────────────────────────────
 
def save_json(obj: dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
 
 
def load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)
 
 
# ─── ICBHI Score ──────────────────────────────────────────────────────────────
 
def icbhi_score(sensitivity: float, specificity: float) -> float:
    """Official ICBHI metric: average of sensitivity and specificity."""
    return (sensitivity + specificity) / 2.0
 
 
# ─── Weighted class sample counts ─────────────────────────────────────────────
 
def compute_sample_weights(labels: List[int],
                           oversample: Dict[int, int]) -> List[float]:
    """
    Compute per-sample weights for WeightedRandomSampler.
    Combines inverse-frequency weighting with explicit oversampling multipliers.
    """
    class_counts = np.bincount(labels, minlength=4).astype(float)
    # avoid division by zero
    class_counts = np.where(class_counts == 0, 1, class_counts)
    inv_freq = 1.0 / class_counts
    # apply oversample multiplier
    for cls, mult in oversample.items():
        inv_freq[cls] *= mult
    weights = [float(inv_freq[l]) for l in labels]
    return weights
 
 
# ─── GPU memory report ────────────────────────────────────────────────────────
 
def gpu_mem_report() -> str:
    if not torch.cuda.is_available():
        return "CPU only"
    used  = torch.cuda.memory_allocated() / 1e9
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    return f"GPU mem: {used:.2f}/{total:.2f} GB"
 
   
