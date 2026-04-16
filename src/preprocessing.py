"""
preprocessing.py — Pipeline audio complet
  - Cyclic padding (8 s)
  - Mel-Spectrogram (128 mels)
  - MFCC + Delta + Delta² (40×3 = 120 coefficients)
  - CQT (84 bins)
  - Normalisation par instance
  - Data augmentation médicalement cohérente
  - Cache optionnel (.npy) pour Kaggle
"""
 
import os
import hashlib
from typing import Dict, Optional, Tuple
 
import numpy as np
import librosa
import torch
 
from config import Config
from utils import cyclic_pad
 
 
# ─── Normalisation ────────────────────────────────────────────────────────────
 
def normalize_2d(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Z-score par instance (H, W) → (H, W)."""
    return (x - x.mean()) / (x.std() + eps)
 
 
def resize_time(x: np.ndarray, target: int = Config.SPEC_TIME) -> np.ndarray:
    """Resize temporal axis (axis=1) to target length using linear interpolation."""
    if x.shape[1] == target:
        return x
    from scipy.ndimage import zoom
    factor = target / x.shape[1]
    return zoom(x, [1, factor], order=1)
 
 
# ─── Feature extraction ───────────────────────────────────────────────────────
 
def extract_mel(audio: np.ndarray, sr: int = Config.SAMPLE_RATE) -> np.ndarray:
    """Mel-Spectrogram in dB → shape (N_MELS, SPEC_TIME)."""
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
    mel_db = resize_time(mel_db, Config.SPEC_TIME)
    return normalize_2d(mel_db).astype(np.float32)
 
 
def extract_mfcc(audio: np.ndarray, sr: int = Config.SAMPLE_RATE) -> np.ndarray:
    """MFCC + Delta + Delta² → shape (N_MFCC*3, SPEC_TIME)."""
    mfcc   = librosa.feature.mfcc(y=audio, sr=sr,
                                   n_mfcc=Config.N_MFCC,
                                   n_fft=Config.N_FFT,
                                   hop_length=Config.HOP_LENGTH)
    delta1 = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)
    feat   = np.concatenate([mfcc, delta1, delta2], axis=0)  # (120, T)
    feat   = resize_time(feat, Config.SPEC_TIME)
    return normalize_2d(feat).astype(np.float32)
 
 
def extract_cqt(audio: np.ndarray, sr: int = Config.SAMPLE_RATE) -> np.ndarray:
    """Constant-Q Transform in dB → shape (N_CQT_BINS, SPEC_TIME)."""
    """Extraction CQT robuste avec protection contre le dépassement de Nyquist."""
    
    fmin = librosa.note_to_hz("C1") # ~32.7 Hz
    nyquist = sr / 2
    
    # Calculer le nombre de bins maximum possible pour ne pas dépasser Nyquist
    # On laisse une marge de sécurité (0.95) pour les largeurs de bande des filtres
    n_bins_max = int(np.floor(Config.CQT_BINS_PER_OCTAVE * np.log2(nyquist * 0.95 / fmin)))
    
    # On prend le minimum entre votre Config (84) et le maximum technique
    n_bins = min(Config.N_CQT_BINS, n_bins_max)

    cqt = np.abs(librosa.cqt(
        y=audio,
        sr=sr,
        hop_length=Config.HOP_LENGTH,
        fmin=fmin,
        n_bins=n_bins,
        bins_per_octave=Config.CQT_BINS_PER_OCTAVE,
        filter_scale=0.8 # Aide à garder les filtres "serrés" sous Nyquist
    ))
    
    cqt_db = librosa.amplitude_to_db(cqt, ref=np.max)
    
    # Si n_bins est inférieur à 84 (ex: 81), on complète avec du vide (padding) 
    # pour que le modèle reçoive toujours la même taille d'image
    if cqt_db.shape[0] < Config.N_CQT_BINS:
        pad_width = Config.N_CQT_BINS - cqt_db.shape[0]
        cqt_db = np.pad(cqt_db, ((0, pad_width), (0, 0)), mode='constant', constant_values=-80)
    elif cqt_db.shape[0] > Config.N_CQT_BINS:
        cqt_db = cqt_db[:Config.N_CQT_BINS, :]
    cqt_db = resize_time(cqt_db, Config.SPEC_TIME)
    return normalize_2d(cqt_db).astype(np.float32)
 
 
def extract_features(audio: np.ndarray,
                     sr: int = Config.SAMPLE_RATE) -> Dict[str, torch.Tensor]:
    """
    Retourne un dict de tenseurs prêts à entrer dans MR-AST.
        mel  : (1, 128, 313)
        mfcc : (1, 120, 313)
        cqt  : (1, 84,  313)
    """
    audio = cyclic_pad(audio, Config.N_SAMPLES)
    audio = audio / (np.max(np.abs(audio)) + 1e-8)
 
    mel  = extract_mel(audio, sr)   # (128, 313)
    mfcc = extract_mfcc(audio, sr)  # (120, 313)
    cqt  = extract_cqt(audio, sr)   # (84, 313)
 
    return {
        "mel":  torch.from_numpy(mel).unsqueeze(0),   # (1,128,313)
        "mfcc": torch.from_numpy(mfcc).unsqueeze(0),  # (1,120,313)
        "cqt":  torch.from_numpy(cqt).unsqueeze(0),   # (1, 84,313)
    }
 
 
# ─── Cache helpers ────────────────────────────────────────────────────────────
 
def _cache_key(audio_path: str, start: float, end: float) -> str:
    raw = f"{audio_path}_{start:.4f}_{end:.4f}"
    return hashlib.md5(raw.encode()).hexdigest()
 
 
def load_or_compute(audio_path: str, start: float, end: float,
                    cache_dir: Optional[str] = None) -> Dict[str, torch.Tensor]:
    """Load cached .npy if exists, else compute and cache."""
    if cache_dir is not None:
        key   = _cache_key(audio_path, start, end)
        cpath = os.path.join(cache_dir, f"{key}.npz")
        if os.path.exists(cpath):
            data = np.load(cpath)
            return {
                "mel":  torch.from_numpy(data["mel"]).unsqueeze(0),
                "mfcc": torch.from_numpy(data["mfcc"]).unsqueeze(0),
                "cqt":  torch.from_numpy(data["cqt"]).unsqueeze(0),
            }
 
    duration = end - start
    audio, sr = librosa.load(audio_path, sr=Config.SAMPLE_RATE,
                              offset=start, duration=duration,
                              mono=True)
    feats = extract_features(audio, sr)
 
    if cache_dir is not None:
        np.savez_compressed(
            cpath,
            mel=feats["mel"].squeeze(0).numpy(),
            mfcc=feats["mfcc"].squeeze(0).numpy(),
            cqt=feats["cqt"].squeeze(0).numpy(),
        )
    return feats
 
 
# ─── Data Augmentation médicale ───────────────────────────────────────────────
 
class MedicalAugmentation:
    """
    Augmentations audio respectant les caractéristiques cliniques :
    - Pas de pitch-shift agressif (altère freq. wheezes)
    - Pas de time-stretch excessif (détruit crackles)
    - Bruit clinique réaliste (SNR 10-25 dB)
    """
 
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
            self._add_breath_noise,
        ]
        chosen = np.random.choice(ops, size=np.random.randint(1, 3), replace=False)
        for op in chosen:
            audio = op(audio)
        return audio
 
    def _add_gaussian_noise(self, audio: np.ndarray) -> np.ndarray:
        """Bruit blanc gaussien (SNR 10-25 dB) — simule bruit clinique ambiant."""
        snr_db    = np.random.uniform(10, 25)
        sig_power = np.mean(audio ** 2) + 1e-10
        noise_pow = sig_power / (10 ** (snr_db / 10))
        noise     = np.random.randn(len(audio)) * np.sqrt(noise_pow)
        return (audio + noise).astype(np.float32)
 
    def _cyclic_shift(self, audio: np.ndarray) -> np.ndarray:
        """Décalage cyclique (0-25% du signal) — invariance à la phase respiratoire."""
        shift = np.random.randint(0, len(audio) // 4)
        return np.roll(audio, shift).astype(np.float32)
 
    def _amplitude_scaling(self, audio: np.ndarray) -> np.ndarray:
        """Gain aléatoire ±3 dB — simule distance stéthoscope variable."""
        gain = np.random.uniform(0.707, 1.414)   # -3 dB to +3 dB
        return np.clip(audio * gain, -1.0, 1.0).astype(np.float32)
 
    def _low_pass_filter(self, audio: np.ndarray) -> np.ndarray:
        """Filtre passe-bas léger — simule vêtements ou graisse sur le stéthoscope."""
        from scipy.signal import butter, filtfilt
        cutoff = np.random.uniform(4000, 7500)   # Hz
        b, a   = butter(2, cutoff / (self.sr / 2), btype="low")
        return filtfilt(b, a, audio).astype(np.float32)
 
    def _add_breath_noise(self, audio: np.ndarray) -> np.ndarray:
        """Ajoute du bruit rose basse fréquence (<200 Hz) — simule bruits cardiaques."""
        from scipy.signal import butter, filtfilt
        noise = np.random.randn(len(audio))
        b, a  = butter(2, 200 / (self.sr / 2), btype="low")
        noise = filtfilt(b, a, noise)
        noise = noise / (np.max(np.abs(noise)) + 1e-8) * 0.05
        return np.clip(audio + noise, -1.0, 1.0).astype(np.float32)
 
 
# ─── SpecAugment (sur spectrogramme) ─────────────────────────────────────────
 
class SpecAugment:
    """
    SpecAugment adapté au domaine médical :
    - masques fréquence (F_mask ≤ 20 bins)
    - masques temporels (T_mask ≤ 40 frames = ~320 ms)
    Appliqué sur le Mel-spectrogram tensor (1, N_MELS, T).
    """
 
    def __init__(self, n_freq_masks: int = 2, n_time_masks: int = 2,
                 freq_mask_max: int = 20, time_mask_max: int = 40,
                 p: float = 0.5):
        self.n_freq   = n_freq_masks
        self.n_time   = n_time_masks
        self.f_max    = freq_mask_max
        self.t_max    = time_mask_max
        self.p        = p
 
    def __call__(self, spec: torch.Tensor) -> torch.Tensor:
        """spec: (1, F, T) or (F, T)."""
        if torch.rand(1).item() > self.p:
            return spec
        x = spec.clone()
        _, F, T = x.shape if x.dim() == 3 else (1, *x.shape)
        if x.dim() == 2:
            x = x.unsqueeze(0)
 
        for _ in range(self.n_freq):
            f  = np.random.randint(0, min(self.f_max, F))
            f0 = np.random.randint(0, F - f + 1)
            x[:, f0:f0 + f, :] = 0.0
 
        for _ in range(self.n_time):
            t  = np.random.randint(0, min(self.t_max, T))
            t0 = np.random.randint(0, T - t + 1)
            x[:, :, t0:t0 + t] = 0.0
 
        return x if spec.dim() == 3 else x.squeeze(0)
 
 
# ─── Mixup intra-classe ───────────────────────────────────────────────────────
 
def intraclass_mixup(
    feats_a: Dict[str, torch.Tensor],
    feats_b: Dict[str, torch.Tensor],
    alpha: float = 0.4,
) -> Dict[str, torch.Tensor]:
    """
    Mixup sur les features spectraux uniquement entre échantillons de MÊME classe.
    Utilisé dans le DataLoader (collate_fn ou dataset.__getitem__).
    """
    lam = np.random.beta(alpha, alpha)
    return {k: lam * feats_a[k] + (1 - lam) * feats_b[k] for k in feats_a}
