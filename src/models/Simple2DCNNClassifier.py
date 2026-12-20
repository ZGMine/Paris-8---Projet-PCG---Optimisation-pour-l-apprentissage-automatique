import torch
import torch.nn as nn
import torchaudio.transforms as T

from .SimpleSSMClassifier import _infer_valid_raw_lengths


class Selectable2DTransform(nn.Module):
    """
    Computes a 2D time-frequency representation inside forward() from raw [B, 1, L]
    waveforms using one of:
      - "mfcc": MFCC coefficients
      - "log_mel": Log-Mel spectrogram (dB)
      - "mel": Magnitude Mel spectrogram
    Optionally appends 1st and 2nd temporal derivatives (deltas) and normalizes
    each recording strictly over its valid (non-padded) frames.
    """
    SUPPORTED_TRANSFORMS = ("mfcc", "log_mel", "mel")

    def __init__(
        self,
        transform_type: str = "log_mel",
        sample_rate: int = 2000,
        n_fft: int = 256,
        hop_length: int = 64,
        n_bins: int = 40,
        f_min: float = 20.0,
        f_max: float = 900.0,
        use_deltas: bool = True,
    ):
        super().__init__()
        if transform_type not in self.SUPPORTED_TRANSFORMS:
            raise ValueError(
                f"Unsupported transform_type='{transform_type}'. "
                f"Expected one of {self.SUPPORTED_TRANSFORMS}."
            )

        self.transform_type = transform_type
        self.hop_length = hop_length
        self.n_bins = n_bins
        self.use_deltas = use_deltas
        self.out_channels = 3 if use_deltas else 1

        if transform_type == "mel":
            self.spec_fn = T.MelSpectrogram(
                sample_rate=sample_rate,
                n_fft=n_fft,
                hop_length=hop_length,
                n_mels=n_bins,
                f_min=f_min,
                f_max=f_max,
                power=1.0,
            )
            self.is_log_mel = False
        elif transform_type == "log_mel":
            self.spec_fn = T.MelSpectrogram(
                sample_rate=sample_rate,
                n_fft=n_fft,
                hop_length=hop_length,
                n_mels=n_bins,
                f_min=f_min,
                f_max=f_max,
                power=2.0,
            )
            self.is_log_mel = True
        else:  # "mfcc"
            self.spec_fn = T.MFCC(
                sample_rate=sample_rate,
                n_mfcc=n_bins,
                melkwargs={
                    "n_fft": n_fft,
                    "hop_length": hop_length,
                    "n_mels": max(64, n_bins),
                    "f_min": f_min,
                    "f_max": f_max,
                },
            )
            self.is_log_mel = False

        self.delta = T.ComputeDeltas() if use_deltas else None
        self.affine_weight = nn.Parameter(torch.ones(1, self.out_channels, 1, 1))
        self.affine_bias = nn.Parameter(torch.zeros(1, self.out_channels, 1, 1))

    def forward(self, x_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x_raw: [B, 1, L_raw]
        valid_raw = _infer_valid_raw_lengths(x_raw)  # [B, 1]

        with torch.amp.autocast(device_type=x_raw.device.type, enabled=False):
            wav = x_raw.squeeze(1).float()  # [B, L_raw]
            base = self.spec_fn(wav)        # [B, n_bins, T]
            num_frames = base.size(-1)
            valid_frames = torch.div(valid_raw, self.hop_length, rounding_mode="floor").clamp(1, num_frames)
            frame_idx = torch.arange(num_frames, device=x_raw.device).unsqueeze(0)
            valid_mask = frame_idx < valid_frames  # [B, T]

            if self.is_log_mel:
                # Per-sample dB conversion (independent of other recordings in the batch)
                base = 10.0 * torch.log10(base.clamp(min=1e-10))
                masked_for_max = base.masked_fill(~valid_mask.unsqueeze(1), -1e9)
                max_db = masked_for_max.amax(dim=(-2, -1), keepdim=True)
                base = torch.maximum(base, max_db - 80.0)

            # Hold last valid frame into padded tail before deltas to avoid silence-cliff spikes
            last_idx = (valid_frames - 1).unsqueeze(1).expand(-1, base.size(1), -1)  # [B, n_bins, 1]
            last_val = base.gather(dim=-1, index=last_idx)
            base = torch.where(valid_mask.unsqueeze(1), base, last_val)

            if self.use_deltas:
                d1 = self.delta(base)
                d2 = self.delta(d1)
                feat = torch.stack([base, d1, d2], dim=1)  # [B, 3, n_bins, T]
            else:
                feat = base.unsqueeze(1)                   # [B, 1, n_bins, T]

            # Masked per-recording standardization (invariant to batch zero-padding)
            m = valid_mask[:, None, None, :].float()  # [B, 1, 1, T]
            denom = (m.sum(dim=(-2, -1), keepdim=True) * feat.size(2)).clamp(min=1.0)
            mean = (feat * m).sum(dim=(-2, -1), keepdim=True) / denom
            var = (((feat - mean) * m) ** 2).sum(dim=(-2, -1), keepdim=True) / denom
            feat = ((feat - mean) / torch.sqrt(var + 1e-5)) * m
            feat = (feat * self.affine_weight + self.affine_bias) * m

        return feat, valid_mask


class Simple2DCNNClassifier(nn.Module):
    """
    Micro 2D-CNN classifier (1,012 parameters, 4 layers):
      Frontend: Selectable2DTransform ("mfcc" | "log_mel" | "mel")
      Layer 1: Conv2d(C_in -> 4, k=3) + BN + GELU + MaxPool2d(2, 2)
      Layer 2: Conv2d(4 -> 6, k=3) + BN + GELU + MaxPool2d(2, 2)
      Layer 3: Conv2d(6 -> 10, k=3) + BN + GELU + MaxPool2d(2, 2)
      Layer 4: Freq-Avg + Masked Mean+Max Time Pooling -> LayerNorm(20) -> Linear(20 -> 2)
    """
    def __init__(
        self,
        num_classes: int = 2,
        transform_type: str = "log_mel",
        sample_rate: int = 2000,
        n_fft: int = 256,
        hop_length: int = 64,
        n_bins: int = 40,
        use_deltas: bool = True,
        channels: tuple[int, int, int] = (4, 6, 10),
        dropout: float = 0.15,
    ):
        super().__init__()
        c1, c2, c3 = channels
        self.config = {
            "num_classes": num_classes,
            "transform_type": transform_type,
            "sample_rate": sample_rate,
            "n_fft": n_fft,
            "hop_length": hop_length,
            "n_bins": n_bins,
            "use_deltas": use_deltas,
            "channels": list(channels),
            "dropout": dropout,
        }
        self.feat_dim = c3 * 2

        self.frontend = Selectable2DTransform(
            transform_type=transform_type,
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_bins=n_bins,
            use_deltas=use_deltas,
        )
        c_in = self.frontend.out_channels

        self.conv_layers = nn.Sequential(
            nn.Conv2d(c_in, c1, kernel_size=3, padding=1),
            nn.BatchNorm2d(c1),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.BatchNorm2d(c2),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(c2, c3, kernel_size=3, padding=1),
            nn.BatchNorm2d(c3),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.head_norm = nn.LayerNorm(self.feat_dim)
        self.head_drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.feat_dim, num_classes)

    def extract_features_and_logits(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat_2d, valid_mask = self.frontend(x)  # [B, C_in, F, T], [B, T]
        h = self.conv_layers(feat_2d)           # [B, c3, F//8, T//8]
        h = h.mean(dim=2)                       # [B, c3, T']

        # Map valid frame count through three MaxPool2d(2, 2) stages (8x time downsample)
        t_out = h.size(-1)
        valid_t = torch.div(valid_mask.long().sum(dim=-1, keepdim=True), 8, rounding_mode="floor").clamp(1, t_out)
        mask_t = (torch.arange(t_out, device=h.device).unsqueeze(0) < valid_t).unsqueeze(1)  # [B, 1, T']

        mask_f = mask_t.float()
        h_mean = (h * mask_f).sum(dim=-1) / mask_f.sum(dim=-1).clamp(min=1.0)
        h_max = h.masked_fill(~mask_t, -1e4).max(dim=-1).values
        feat = self.head_norm(torch.cat([h_mean, h_max], dim=-1))  # [B, 2*c3]
        logits = self.classifier(self.head_drop(feat))
        return feat, logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, logits = self.extract_features_and_logits(x)
        return logits

    @classmethod
    def from_checkpoint(cls, checkpoint_path, device=None):
        map_location = device if device is not None else "cpu"
        ckpt = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
        cfg = dict(ckpt["model_config"])
        cfg["channels"] = tuple(cfg["channels"])
        model = cls(**cfg)
        if device is not None:
            model = model.to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        return model, ckpt
