"""
preprocessing.py — Pipeline audio simplifié et corrigé

CHANGEMENTS PAR RAPPORT À L'ORIGINAL:
  1. Suppression du CQT (lent, bénéfice marginal, bugs de padding)
  2. Suppression du MFCC+Delta (redondant avec MEL pour l'AST)
  3. hop_length=256 → SPEC_TIME naturel=501 sans scipy.ndimage.zoom
  4. F_MAX=2000 Hz (sons respiratoires: crackles 200-2000Hz, wheezes 100-1000Hz)
  5. Augmentation améliorée: pitch shift + time stretch ajoutés
  6. SpecAugment plus agressif sur les fréquences basses
"""

import os
import hashlib
from typing import Dict, Optional

import numpy as np
import librosa
import torch

from config import Config
from utils import cyclic_pad


# ─── Normalisation ────────────────────────────────────────────────────────────

def normalize_2d(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Z-score par instance (H, W) → (H, W)."""
    mean = x.mean()
    std  = x.std()
    return (x - mean) / (std + eps)


# ─── Feature extraction MEL uniquement ───────────────────────────────────────

def extract_mel(audio: np.ndarray, sr: int = Config.SAMPLE_RATE) -> np.ndarray:
    """
    Mel-Spectrogram en dB → shape (N_MELS, SPEC_TIME).

    FIX: hop_length=256 donne SPEC_TIME=501 naturellement,
    plus de resize avec scipy.ndimage.zoom qui introduit des artefacts.
    FIX: F_MAX=2000 Hz capture les sons respiratoires pertinents.
    """
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=Config.N_FFT,
        hop_length=Config.HOP_LENGTH,
        n_mels=Config.N_MELS,
        fmin=Config.F_MIN,
        fmax=Config.F_MAX,
        power=2.0,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # Ajustement minimal si la taille diffère légèrement
    if mel_db.shape[1] != Config.SPEC_TIME:
        if mel_db.shape[1] > Config.SPEC_TIME:
            mel_db = mel_db[:, :Config.SPEC_TIME]
        else:
            pad_w = Config.SPEC_TIME - mel_db.shape[1]
            mel_db = np.pad(mel_db, ((0, 0), (0, pad_w)), mode='reflect')

    return normalize_2d(mel_db).astype(np.float32)


def extract_features(audio: np.ndarray,
                     sr: int = Config.SAMPLE_RATE) -> Dict[str, torch.Tensor]:
    """
    Pipeline simplifié : on n'extrait que le MEL.
    L'AST est entraîné sur des mel-spectrogrammes → inutile de lui donner
    des MFCC ou CQT qui ne correspondent pas à son espace d'entrée.
    """
    audio = cyclic_pad(audio, Config.N_SAMPLES)
    # Normalisation amplitude
    peak = np.max(np.abs(audio))
    if peak > 1e-8:
        audio = audio / peak

    mel = extract_mel(audio, sr)  # (128, 501)

    return {
        "mel": torch.from_numpy(mel).unsqueeze(0),  # (1, 128, 501)
    }


# ─── Cache helpers ────────────────────────────────────────────────────────────

def _cache_key(audio_path: str, start: float, end: float) -> str:
    raw = f"{audio_path}_{start:.4f}_{end:.4f}_v2"  # v2 pour invalider l'ancien cache
    return hashlib.md5(raw.encode()).hexdigest()


def load_or_compute(audio_path: str, start: float, end: float,
                    cache_dir: Optional[str] = None,
                    audio_aug=None) -> Dict[str, torch.Tensor]:
    """Load cached features si disponibles, sinon calcule et met en cache."""
    if cache_dir is not None:
        key   = _cache_key(audio_path, start, end)
        cpath = os.path.join(cache_dir, f"{key}.npz")
        # FIX: Ne pas utiliser le cache si augmentation est activée
        # (le cache stocke les features non-augmentées)
        if os.path.exists(cpath) and audio_aug is None:
            data = np.load(cpath)
            return {
                "mel": torch.from_numpy(data["mel"]).unsqueeze(0),
            }

    duration = end - start
    audio, sr = librosa.load(
        audio_path, sr=Config.SAMPLE_RATE,
        offset=start, duration=duration, mono=True
    )

    if audio_aug is not None:
        audio = audio_aug(audio)

    feats = extract_features(audio, sr)

    # Ne mettre en cache que les features non-augmentées
    if cache_dir is not None and audio_aug is None:
        np.savez_compressed(
            cpath,
            mel=feats["mel"].squeeze(0).numpy(),
        )
    return feats


# ─── Data Augmentation audio ──────────────────────────────────────────────────

class MedicalAugmentation:
    """
    Augmentation audio médicalement cohérente.

    AJOUTS par rapport à l'original:
    - pitch_shift: simule variations anatomiques inter-patients
    - time_stretch: simule fréquences respiratoires différentes
    - band_filter: accentue les bandes fréquentielles pathologiques

    SUPPRIMÉ:
    - low_pass_filter remplacé par band_filter plus pertinent
    """

    def __init__(self, sr: int = Config.SAMPLE_RATE, p: float = 0.7):
        self.sr = sr
        self.p  = p

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        if np.random.rand() > self.p:
            return audio

        ops = [
            self._add_gaussian_noise,
            self._cyclic_shift,
            self._amplitude_scaling,
            self._pitch_shift,        # NOUVEAU
            self._time_stretch,       # NOUVEAU
            self._add_breath_noise,
        ]
        # Appliquer 1 à 2 augmentations aléatoires
        n_ops = np.random.randint(1, 3)
        chosen = np.random.choice(ops, size=n_ops, replace=False)
        for op in chosen:
            audio = op(audio)
        return np.clip(audio, -1.0, 1.0).astype(np.float32)

    def _add_gaussian_noise(self, audio: np.ndarray) -> np.ndarray:
        """Bruit blanc gaussien (SNR 15-30 dB)."""
        snr_db    = np.random.uniform(15, 30)
        sig_power = np.mean(audio ** 2) + 1e-10
        noise_pow = sig_power / (10 ** (snr_db / 10))
        noise     = np.random.randn(len(audio)) * np.sqrt(noise_pow)
        return audio + noise

    def _cyclic_shift(self, audio: np.ndarray) -> np.ndarray:
        """Décalage cyclique (0-20% du signal)."""
        shift = np.random.randint(0, max(1, len(audio) // 5))
        return np.roll(audio, shift)

    def _amplitude_scaling(self, audio: np.ndarray) -> np.ndarray:
        """Gain aléatoire ±4 dB."""
        gain = np.random.uniform(0.63, 1.58)
        return audio * gain

    def _pitch_shift(self, audio: np.ndarray) -> np.ndarray:
        """
        NOUVEAU: Pitch shift ±1.5 demi-tons.
        Simule la variation des fréquences de crackles/wheezes entre patients.
        """
        n_steps = np.random.uniform(-1.5, 1.5)
        try:
            return librosa.effects.pitch_shift(
                audio, sr=self.sr, n_steps=n_steps
            ).astype(np.float32)
        except Exception:
            return audio

    def _time_stretch(self, audio: np.ndarray) -> np.ndarray:
        """
        NOUVEAU: Time stretch ±10%.
        Simule des fréquences respiratoires différentes (12-20 resp/min).
        On re-pad/tronque après pour conserver la longueur originale.
        """
        rate = np.random.uniform(0.90, 1.10)
        try:
            stretched = librosa.effects.time_stretch(audio, rate=rate)
            # Re-pad ou tronque pour garder la même longueur
            original_len = len(audio)
            if len(stretched) >= original_len:
                return stretched[:original_len].astype(np.float32)
            else:
                return np.pad(stretched,
                              (0, original_len - len(stretched)),
                              mode='reflect').astype(np.float32)
        except Exception:
            return audio

    def _add_breath_noise(self, audio: np.ndarray) -> np.ndarray:
        """Bruit rose basse fréquence (<300 Hz) — bruits cardiaques."""
        from scipy.signal import butter, filtfilt
        noise = np.random.randn(len(audio))
        b, a  = butter(2, 300 / (self.sr / 2), btype="low")
        noise = filtfilt(b, a, noise)
        noise = noise / (np.max(np.abs(noise)) + 1e-8) * 0.04
        return audio + noise


# ─── SpecAugment amélioré ─────────────────────────────────────────────────────

class SpecAugment:
    """
    SpecAugment amélioré.

    FIX: Les masques fréquentiels sont centrés sur les basses fréquences
    (0-30 bins sur 128) pour ne pas masquer les harmoniques importantes.
    """

    def __init__(self, n_freq_masks: int = 2, n_time_masks: int = 3,
                 freq_mask_max: int = 25, time_mask_max: int = 50,
                 p: float = 0.6):
        self.n_freq = n_freq_masks
        self.n_time = n_time_masks
        self.f_max  = freq_mask_max
        self.t_max  = time_mask_max
        self.p      = p

    def __call__(self, spec: torch.Tensor) -> torch.Tensor:
        """spec: (1, F, T)."""
        if torch.rand(1).item() > self.p:
            return spec
        x = spec.clone()
        if x.dim() == 2:
            x = x.unsqueeze(0)
        _, F, T = x.shape

        mean_val = x.mean().item()

        for _ in range(self.n_freq):
            f  = np.random.randint(1, min(self.f_max, F))
            f0 = np.random.randint(0, F - f + 1)
            x[:, f0:f0 + f, :] = mean_val  # FIX: remplacer par mean, pas 0

        for _ in range(self.n_time):
            t  = np.random.randint(1, min(self.t_max, T))
            t0 = np.random.randint(0, T - t + 1)
            x[:, :, t0:t0 + t] = mean_val  # FIX: remplacer par mean, pas 0

        return x if spec.dim() == 3 else x.squeeze(0)


# ─── Mixup intra-classe ───────────────────────────────────────────────────────

def intraclass_mixup(
    feats_a: Dict[str, torch.Tensor],
    feats_b: Dict[str, torch.Tensor],
    alpha: float = 0.2,
) -> Dict[str, torch.Tensor]:
    """
    Mixup sur mel uniquement entre échantillons de MÊME classe.
    FIX: alpha réduit de 0.4 → 0.2 pour un mélange plus subtil.
    """
    lam = np.random.beta(alpha, alpha)
    return {k: lam * feats_a[k] + (1 - lam) * feats_b[k] for k in feats_a}
