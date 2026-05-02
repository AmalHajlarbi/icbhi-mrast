"""
preprocessing.py — Pipeline audio Mel + MFCC pour BiLSTM
Le LSTM lit la séquence temporelle frame par frame.
Chaque frame = vecteur [mel_bins + mfcc_coeffs] = [64 + 40] = 104 dims.
"""

import os
import hashlib
from typing import Dict, Optional

import numpy as np
import librosa
import torch

from config import Config
from utils import cyclic_pad


def normalize_2d(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return (x - x.mean()) / (x.std() + eps)


def resize_time(x: np.ndarray, target: int = Config.SPEC_TIME) -> np.ndarray:
    if x.shape[1] == target:
        return x
    from scipy.ndimage import zoom
    factor = target / x.shape[1]
    return zoom(x, [1, factor], order=1)


def extract_mel(audio: np.ndarray, sr: int = Config.SAMPLE_RATE) -> np.ndarray:
    """Mel-Spectrogram → (N_MELS, SPEC_TIME)"""
    mel = librosa.feature.melspectrogram(
        y=audio, sr=sr,
        n_fft=Config.N_FFT,
        hop_length=Config.HOP_LENGTH,
        n_mels=Config.N_MELS,
        fmin=Config.F_MIN,
        fmax=Config.F_MAX,
        power=2.0,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = resize_time(mel_db, Config.SPEC_TIME)
    return normalize_2d(mel_db).astype(np.float32)


def extract_mfcc(audio: np.ndarray, sr: int = Config.SAMPLE_RATE) -> np.ndarray:
    """MFCC → (N_MFCC, SPEC_TIME)"""
    mfcc = librosa.feature.mfcc(
        y=audio, sr=sr,
        n_mfcc=Config.N_MFCC,
        n_fft=Config.N_FFT,
        hop_length=Config.HOP_LENGTH,
    )
    mfcc = resize_time(mfcc, Config.SPEC_TIME)
    return normalize_2d(mfcc).astype(np.float32)


def extract_features(audio: np.ndarray,
                     sr: int = Config.SAMPLE_RATE) -> Dict[str, torch.Tensor]:
    """
    Retourne un dict de tenseurs pour le BiLSTM.
      mel  : (1, N_MELS, SPEC_TIME)    pour la branche CNN
      mfcc : (1, N_MFCC, SPEC_TIME)    pour la branche CNN (si USE_MFCC)
      seq  : (SPEC_TIME, N_MELS+N_MFCC) séquence temporelle pour le LSTM
    """
    audio = cyclic_pad(audio, Config.N_SAMPLES)
    audio = audio / (np.max(np.abs(audio)) + 1e-8)

    mel  = extract_mel(audio, sr)    # (N_MELS, T)
    mfcc = extract_mfcc(audio, sr)   # (N_MFCC, T)

    # Séquence temporelle : transposer pour avoir (T, features)
    # Le LSTM lit frame par frame : frame_t = [mel_t ; mfcc_t]
    if Config.USE_MFCC:
        seq = np.concatenate([mel, mfcc], axis=0).T   # (T, N_MELS+N_MFCC)
    else:
        seq = mel.T                                    # (T, N_MELS)

    return {
        "mel":  torch.from_numpy(mel).unsqueeze(0),    # (1, N_MELS, T)
        "mfcc": torch.from_numpy(mfcc).unsqueeze(0),   # (1, N_MFCC, T)
        "seq":  torch.from_numpy(seq),                  # (T, feat_dim)
    }


# ─── Cache ────────────────────────────────────────────────────────────────────

def _cache_key(audio_path: str, start: float, end: float) -> str:
    raw = f"{audio_path}_{start:.4f}_{end:.4f}_lstm"
    return hashlib.md5(raw.encode()).hexdigest()


def load_or_compute(audio_path: str, start: float, end: float,
                    cache_dir: Optional[str] = None) -> Dict[str, torch.Tensor]:
    if cache_dir is not None:
        key   = _cache_key(audio_path, start, end)
        cpath = os.path.join(cache_dir, f"{key}.npz")
        if os.path.exists(cpath):
            data = np.load(cpath)
            result = {
                "mel":  torch.from_numpy(data["mel"]).unsqueeze(0),
                "mfcc": torch.from_numpy(data["mfcc"]).unsqueeze(0),
                "seq":  torch.from_numpy(data["seq"]),
            }
            return result

    duration = end - start
    audio, sr = librosa.load(audio_path, sr=Config.SAMPLE_RATE,
                              offset=start, duration=duration, mono=True)
    feats = extract_features(audio, sr)

    if cache_dir is not None:
        np.savez_compressed(
            cpath,
            mel=feats["mel"].squeeze(0).numpy(),
            mfcc=feats["mfcc"].squeeze(0).numpy(),
            seq=feats["seq"].numpy(),
        )
    return feats


# ─── Augmentation audio médicale ─────────────────────────────────────────────

class MedicalAugmentation:
    def __init__(self, sr: int = Config.SAMPLE_RATE, p: float = 0.5):
        self.sr = sr
        self.p  = p

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        if np.random.rand() > self.p:
            return audio
        ops = [
            self._add_gaussian_noise,
            self._cyclic_shift,
            self._amplitude_scaling,
            self._low_pass_filter,
        ]
        chosen = np.random.choice(ops, size=np.random.randint(1, 3), replace=False)
        for op in chosen:
            audio = op(audio)
        return audio

    def _add_gaussian_noise(self, audio):
        snr_db    = np.random.uniform(10, 25)
        sig_power = np.mean(audio ** 2) + 1e-10
        noise_pow = sig_power / (10 ** (snr_db / 10))
        noise     = np.random.randn(len(audio)) * np.sqrt(noise_pow)
        return (audio + noise).astype(np.float32)

    def _cyclic_shift(self, audio):
        shift = np.random.randint(0, len(audio) // 4)
        return np.roll(audio, shift).astype(np.float32)

    def _amplitude_scaling(self, audio):
        gain = np.random.uniform(0.707, 1.414)
        return np.clip(audio * gain, -1.0, 1.0).astype(np.float32)

    def _low_pass_filter(self, audio):
        from scipy.signal import butter, filtfilt
        cutoff = np.random.uniform(4000, 7500)
        b, a   = butter(2, cutoff / (self.sr / 2), btype="low")
        return filtfilt(b, a, audio).astype(np.float32)


class SpecAugment:
    """SpecAugment sur le mel-spectrogram."""
    def __init__(self, n_freq_masks=2, n_time_masks=2,
                 freq_mask_max=15, time_mask_max=30, p=0.5):
        self.n_freq = n_freq_masks
        self.n_time = n_time_masks
        self.f_max  = freq_mask_max
        self.t_max  = time_mask_max
        self.p      = p

    def __call__(self, spec: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() > self.p:
            return spec
        x = spec.clone()
        if x.dim() == 2:
            x = x.unsqueeze(0)
        _, F, T = x.shape

        for _ in range(self.n_freq):
            f  = np.random.randint(0, min(self.f_max, F))
            f0 = np.random.randint(0, max(1, F - f))
            x[:, f0:f0 + f, :] = 0.0

        for _ in range(self.n_time):
            t  = np.random.randint(0, min(self.t_max, T))
            t0 = np.random.randint(0, max(1, T - t))
            x[:, :, t0:t0 + t] = 0.0

        return x if spec.dim() == 3 else x.squeeze(0)


def intraclass_mixup(feats_a, feats_b, alpha=0.4):
    lam = np.random.beta(alpha, alpha)
    return {k: lam * feats_a[k] + (1 - lam) * feats_b[k] for k in feats_a}
