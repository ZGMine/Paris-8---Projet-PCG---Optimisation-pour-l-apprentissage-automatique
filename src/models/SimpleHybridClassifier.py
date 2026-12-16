import torch
import torch.nn as nn
import torchaudio.transforms as T


def _infer_valid_raw_lengths(x_raw: torch.Tensor) -> torch.Tensor:
    """
    Infers valid (non-zero-padded) sample count for each waveform in [B, 1, L_raw].
    Returns integer tensor of shape [B, 1] clamped to [1, L_raw].
    """
    non_zero = x_raw.abs().sum(dim=1) > 0  # [B, L_raw]
    idx = torch.arange(x_raw.size(-1), device=x_raw.device).unsqueeze(0)
    has_signal = non_zero.any(dim=-1, keepdim=True)
    last_idx = (non_zero.long() * (idx + 1)).max(dim=-1, keepdim=True).values
    return torch.where(has_signal, last_idx, torch.full_like(last_idx, x_raw.size(-1)))


# ==============================================================================
# 1. Configurable 2D Audio Transform (MFCC | Log-Mel | Mel Spectrogram)
# ==============================================================================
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


# ==============================================================================
# 2. Simplest Standalone 1D Real SSM (~9.7k parameters, 4 layers)
# ==============================================================================
class MinimalRealSSM(nn.Module):
    """
    Minimal purely-real diagonal continuous-time State Space Layer:
      h'(t) = -exp(log_A) h(t) + B x(t),   y(t) = C h(t) + D x(t)
    Evaluated via O(L log L) causal FFT convolution with multi-timescale dt init.
    """
    def __init__(self, d_model: int = 32, d_state: int = 24):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state

        log_a = torch.log(0.5 + torch.arange(d_state, dtype=torch.float32))
        self.log_A = nn.Parameter(log_a.repeat(d_model, 1))
        self.B = nn.Parameter(torch.randn(d_model, d_state) * (2.0 / d_state) ** 0.5)
        self.C = nn.Parameter(torch.randn(d_model, d_state) * (2.0 / d_state) ** 0.5)
        self.D = nn.Parameter(torch.ones(d_model))

        # Log-uniform step sizes in [0.001, 0.05] for short & long cardiac timescales
        log_dt = torch.linspace(torch.log(torch.tensor(0.001)), torch.log(torch.tensor(0.05)), d_model)
        self.log_dt = nn.Parameter(log_dt)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, d_model, L]
        orig_dtype = x.dtype
        _, _, L = x.shape
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_f32 = x.float()
            dt = torch.exp(self.log_dt).unsqueeze(-1)            # [D, 1]
            A = -torch.exp(self.log_A)                           # [D, N]
            t = torch.arange(L, device=x.device, dtype=torch.float32).view(1, 1, L)
            cb_dt = (self.C * self.B * dt).unsqueeze(-1)         # [D, N, 1]
            kernel = torch.sum(cb_dt * torch.exp((A * dt).unsqueeze(-1) * t), dim=1)  # [D, L]

            n_fft = 2 * L
            y = torch.fft.irfft(
                torch.fft.rfft(x_f32, n=n_fft) * torch.fft.rfft(kernel, n=n_fft),
                n=n_fft,
            )[..., :L]
            y = y + x_f32 * self.D.unsqueeze(-1)
        return y.to(orig_dtype)


class SimpleSSMClassifier(nn.Module):
    """
    Brand-new ultra-compact 1D raw-waveform SSM classifier (~9.7k parameters, 4 layers):
      Layer 1: Conv1d(1 -> 24, k=15, s=8) + BN + GELU
      Layer 2: Conv1d(24 -> 32, k=7, s=4) + BN + GELU
      Layer 3: Pre-LayerNorm + MinimalRealSSM(32, 24) + GELU + Linear(32 -> 32) + Residual
      Layer 4: Masked Mean+Max Temporal Pooling -> LayerNorm(64) -> Linear(64 -> 2)
    """
    def __init__(
        self,
        num_classes: int = 2,
        stem_channels: int = 24,
        d_model: int = 32,
        d_state: int = 24,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.config = {
            "num_classes": num_classes,
            "stem_channels": stem_channels,
            "d_model": d_model,
            "d_state": d_state,
            "dropout": dropout,
        }
        self.feat_dim = d_model * 2

        self.stem = nn.Sequential(
            nn.Conv1d(1, stem_channels, kernel_size=15, stride=8, padding=7),
            nn.BatchNorm1d(stem_channels),
            nn.GELU(),
            nn.Conv1d(stem_channels, d_model, kernel_size=7, stride=4, padding=3),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )

        self.ssm_norm = nn.LayerNorm(d_model)
        self.ssm = MinimalRealSSM(d_model=d_model, d_state=d_state)
        self.ssm_act = nn.GELU()
        self.ssm_proj = nn.Linear(d_model, d_model)
        self.ssm_drop = nn.Dropout(dropout)

        self.head_norm = nn.LayerNorm(self.feat_dim)
        self.head_drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.feat_dim, num_classes)

    def extract_features_and_logits(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, 1, L_raw]
        valid_raw = _infer_valid_raw_lengths(x)
        l1 = torch.div(valid_raw - 1, 8, rounding_mode="floor") + 1
        l2 = torch.div(l1 - 1, 4, rounding_mode="floor") + 1

        h = self.stem(x)  # [B, d_model, L_2]
        t_len = h.size(-1)
        valid_l2 = l2.clamp(1, t_len)
        mask = (torch.arange(t_len, device=x.device).unsqueeze(0) < valid_l2).unsqueeze(1)  # [B, 1, L_2]

        # Single MinimalRealSSM residual block
        h_norm = self.ssm_norm(h.transpose(1, 2)).transpose(1, 2)
        y = self.ssm_act(self.ssm(h_norm))
        y = self.ssm_drop(self.ssm_proj(y.transpose(1, 2)).transpose(1, 2))
        h = h + y

        # Masked Mean + Masked Max pooling over valid (non-padded) timesteps
        mask_f = mask.float()
        h_mean = (h * mask_f).sum(dim=-1) / mask_f.sum(dim=-1).clamp(min=1.0)
        h_max = h.masked_fill(~mask, -1e4).max(dim=-1).values
        feat = self.head_norm(torch.cat([h_mean, h_max], dim=-1))  # [B, 2*d_model]
        logits = self.classifier(self.head_drop(feat))
        return feat, logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, logits = self.extract_features_and_logits(x)
        return logits

    @classmethod
    def from_checkpoint(cls, checkpoint_path, device=None):
        map_location = device if device is not None else "cpu"
        ckpt = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
        model = cls(**ckpt["model_config"])
        if device is not None:
            model = model.to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        return model, ckpt


# ==============================================================================
# 3. Simplest Standalone 2D-CNN (~19.5k parameters, 4 layers)
# ==============================================================================
class Simple2DCNNClassifier(nn.Module):
    """
    Ultra-compact 2D-CNN classifier (~19.5k parameters, 4 layers):
      Frontend: Selectable2DTransform ("mfcc" | "log_mel" | "mel")
      Layer 1: Conv2d(C_in -> 16, k=3) + BN + GELU + MaxPool2d(2, 2)
      Layer 2: Conv2d(16 -> 32, k=3) + BN + GELU + MaxPool2d(2, 2)
      Layer 3: Conv2d(32 -> 48, k=3) + BN + GELU + MaxPool2d(2, 2)
      Layer 4: Freq-Avg + Masked Mean+Max Time Pooling -> LayerNorm(96) -> Linear(96 -> 2)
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
        channels: tuple[int, int, int] = (16, 32, 48),
        dropout: float = 0.25,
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


# ==============================================================================
# 4. Compact Gated Multimodal Hybrid (SimpleSSM + Simple2DCNN + Gated Router)
# ==============================================================================
class SimpleGatedHybridClassifier(nn.Module):
    """
    Lightweight multimodal hybrid (~35k parameters, 8 layers total):
      - 1D Temporal Branch: SimpleSSMClassifier (~9.7k params, 3 feature layers)
      - 2D Spectral Branch: Simple2DCNNClassifier (~19.5k params, 3 feature layers)
      - Gated Router (2 linear layers): computes input-dependent modality relevance
        weights [g_ssm(x), g_cnn(x)] = softmax(router(x)) plus a small cross-modal
        refinement term. Uses modality dropout during training so both branches
        remain strong and calibrated on their own.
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
        ssm_stem_channels: int = 24,
        ssm_d_model: int = 32,
        ssm_d_state: int = 24,
        cnn_channels: tuple[int, int, int] = (16, 32, 48),
        gate_hidden: int = 32,
        dropout: float = 0.20,
        modality_dropout: float = 0.20,
    ):
        super().__init__()
        self.config = {
            "num_classes": num_classes,
            "transform_type": transform_type,
            "sample_rate": sample_rate,
            "n_fft": n_fft,
            "hop_length": hop_length,
            "n_bins": n_bins,
            "use_deltas": use_deltas,
            "ssm_stem_channels": ssm_stem_channels,
            "ssm_d_model": ssm_d_model,
            "ssm_d_state": ssm_d_state,
            "cnn_channels": list(cnn_channels),
            "gate_hidden": gate_hidden,
            "dropout": dropout,
            "modality_dropout": modality_dropout,
        }
        self.modality_dropout = modality_dropout

        self.ssm = SimpleSSMClassifier(
            num_classes=num_classes,
            stem_channels=ssm_stem_channels,
            d_model=ssm_d_model,
            d_state=ssm_d_state,
            dropout=min(dropout, 0.15),
        )
        self.cnn = Simple2DCNNClassifier(
            num_classes=num_classes,
            transform_type=transform_type,
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_bins=n_bins,
            use_deltas=use_deltas,
            channels=cnn_channels,
            dropout=dropout,
        )

        router_in = self.ssm.feat_dim + self.cnn.feat_dim + 2 * num_classes
        self.router_fc = nn.Sequential(
            nn.Linear(router_in, gate_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.router_gate = nn.Linear(gate_hidden, 2)
        self.router_refine = nn.Linear(gate_hidden, num_classes)

    def forward_with_details(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        ssm_feat, ssm_logits = self.ssm.extract_features_and_logits(x)
        cnn_feat, cnn_logits = self.cnn.extract_features_and_logits(x)

        router_input = torch.cat([ssm_feat, cnn_feat, ssm_logits, cnn_logits], dim=-1)
        h_r = self.router_fc(router_input)
        gates = torch.softmax(self.router_gate(h_r), dim=-1)  # [B, 2] -> [g_ssm, g_cnn]
        refine = self.router_refine(h_r)                      # [B, num_classes]

        g_ssm = gates[:, 0:1]
        g_cnn = gates[:, 1:2]
        fused_logits = g_ssm * ssm_logits + g_cnn * cnn_logits + 0.5 * refine

        if self.training and self.modality_dropout > 0.0:
            # Per-sample modality dropout prevents either branch from dominating early
            u = torch.rand(x.size(0), 1, device=x.device)
            only_ssm = u < self.modality_dropout
            only_cnn = (u >= self.modality_dropout) & (u < 2.0 * self.modality_dropout)
            logits = torch.where(only_ssm, ssm_logits, torch.where(only_cnn, cnn_logits, fused_logits))
        else:
            logits = fused_logits

        return {
            "logits": logits,
            "ssm_logits": ssm_logits,
            "cnn_logits": cnn_logits,
            "gates": gates,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_details(x)["logits"]

    @classmethod
    def from_checkpoint(cls, checkpoint_path, device=None):
        map_location = device if device is not None else "cpu"
        ckpt = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
        cfg = dict(ckpt["model_config"])
        cfg["cnn_channels"] = tuple(cfg["cnn_channels"])
        model = cls(**cfg)
        if device is not None:
            model = model.to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        return model, ckpt
