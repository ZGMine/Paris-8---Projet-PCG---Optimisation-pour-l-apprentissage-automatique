"""
Représentation temps-fréquence des PCG pour le CNN 2D (version 2).

Chaque enregistrement est transformé une seule fois en spectrogramme Log-Mel
complet, puis mis en cache sur disque (outputs/cache/). L'entraînement tire
ensuite des fenêtres de 5 s dans ces spectrogrammes.
"""

from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.transforms as T

from src.preprocess.PCGDataset import PCGDataset


DATA_ROOT = "classification-of-heart-sound-recordings-the-physionetcomputing-in-cardiology-challenge-2016-1.0.0"
FOLDERS = ["training-a", "training-b", "training-c", "training-d", "training-e", "training-f"]


@dataclass(frozen=True)
class FeatureConfig:
    sample_rate: int = 2000
    n_fft: int = 256
    hop_length: int = 64          # 32 ms -> 31,25 trames par seconde
    n_mels: int = 32
    f_min: float = 25.0
    f_max: float = 400.0          # bande des bruits B1 / B2 et de la plupart des souffles
    deltas: bool = True           # ajoute les canaux delta et delta-delta

    @property
    def frames_per_second(self):
        return self.sample_rate / self.hop_length

    def tag(self):
        return (f"mel{self.n_mels}_f{int(self.f_min)}-{int(self.f_max)}"
                f"_n{self.n_fft}_h{self.hop_length}{'_d' if self.deltas else ''}")


def load_records(root=DATA_ROOT):
    """Liste (chemin, label, sous-base) dans l'ordre a -> f, identique à la version 1."""
    records = []
    for folder in FOLDERS:
        dataset = PCGDataset(f"{root}/{folder}")
        records += [(path, label, folder[-1]) for path, label in dataset.records]
    return records


def compute_logmel(waveform, cfg: FeatureConfig):
    """Signal brut [N] -> Log-Mel [C, n_mels, trames] (C = 3 avec les deltas, sinon 1)."""
    waveform = (waveform - waveform.mean()) / (waveform.std() + 1e-8)
    mel = T.MelSpectrogram(sample_rate=cfg.sample_rate, n_fft=cfg.n_fft,
                           hop_length=cfg.hop_length, n_mels=cfg.n_mels,
                           f_min=cfg.f_min, f_max=cfg.f_max)(waveform)
    log_mel = torch.log(mel.clamp_min(1e-10))
    # Normalisation par bande (moyenne cepstrale) : atténue l'effet du stéthoscope
    log_mel = log_mel - log_mel.mean(dim=-1, keepdim=True)
    channels = [log_mel]
    if cfg.deltas:
        delta = T.ComputeDeltas(win_length=5)(log_mel)
        channels += [delta, T.ComputeDeltas(win_length=5)(delta)]
    return torch.stack(channels).float()


def build_cache(cfg: FeatureConfig = FeatureConfig(), cache_dir="outputs/cache", root=DATA_ROOT):
    """Calcule (ou recharge) les spectrogrammes de toute la base."""
    cache_path = Path(cache_dir) / f"features_{cfg.tag()}.pt"
    if cache_path.exists():
        return torch.load(cache_path, weights_only=False)

    records = load_records(root)
    specs, labels, subsets, names = [], [], [], []
    for path, label, subset in records:
        signal, sr = sf.read(path, dtype="float32")
        assert sr == cfg.sample_rate, f"{path}: fréquence {sr} Hz inattendue"
        specs.append(compute_logmel(torch.from_numpy(signal), cfg))
        labels.append(label)
        subsets.append(subset)
        names.append(Path(path).stem)

    cache = {"specs": specs, "labels": np.array(labels), "subsets": np.array(subsets),
             "names": names, "config": asdict(cfg)}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, cache_path)
    return cache
