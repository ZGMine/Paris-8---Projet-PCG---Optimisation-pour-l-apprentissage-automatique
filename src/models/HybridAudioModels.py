import torch
import torch.nn as nn
import torchaudio.transforms as T
import torchvision.models as tv_models

from .AudioSSMClassifier import AudioSSMClassifier, MaskedAttentivePooling


def _infer_raw_valid_lengths(x_raw: torch.Tensor) -> torch.Tensor:
    """
    Infers valid (non-zero-padded) raw waveform lengths from [B, 1, L_raw].
    Returns shape [B, 1] with values in [1, L_raw].
    """
    non_zero = x_raw.abs().sum(dim=1) > 0  # [B, L_raw]
    idx = torch.arange(x_raw.size(-1), device=x_raw.device).unsqueeze(0)
    has_signal = non_zero.any(dim=-1, keepdim=True)
    last_idx = (non_zero.long() * (idx + 1)).max(dim=-1, keepdim=True).values
    return torch.where(has_signal, last_idx, torch.full_like(last_idx, x_raw.size(-1)))


class InternalLogMelFrontend(nn.Module):
    """
    Computes 3-channel [Log-Mel, Delta, Delta-Delta] features inside forward()
    directly from raw [B, 1, L_raw] waveforms without modifying dataset transforms.
    """
    def __init__(
        self,
        sample_rate: int = 2000,
        n_fft: int = 256,
        hop_length: int = 64,
        n_mels: int = 64,
        f_min: float = 20.0,
        f_max: float = 900.0,
    ):
        super().__init__()
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.mel = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max,
            power=2.0,
        )
        self.to_db = T.AmplitudeToDB(stype="power", top_db=80.0)
        self.delta = T.ComputeDeltas()
        self.norm = nn.InstanceNorm2d(3, affine=True)

    def forward(self, x_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x_raw: [B, 1, L_raw]
        valid_raw = _infer_raw_valid_lengths(x_raw)  # [B, 1]

        with torch.amp.autocast(device_type=x_raw.device.type, enabled=False):
            wav = x_raw.squeeze(1).float()  # [B, L_raw]
            mel_spec = self.mel(wav)        # [B, n_mels, T]
            log_mel = self.to_db(mel_spec)  # [B, n_mels, T]
            d1 = self.delta(log_mel)
            d2 = self.delta(d1)
            feat = torch.stack([log_mel, d1, d2], dim=1)  # [B, 3, n_mels, T]
            feat = self.norm(feat)

        num_frames = feat.size(-1)
        valid_frames = (torch.div(valid_raw, self.hop_length, rounding_mode="floor") + 1).clamp(1, num_frames)
        frame_idx = torch.arange(num_frames, device=x_raw.device).unsqueeze(0)
        valid_mask = frame_idx < valid_frames  # [B, T]
        return feat, valid_mask


# ==============================================================================
# 1. Pretrained 2D-CNN on Internal 3-Channel Log-Mel Spectrograms
# ==============================================================================
class Spectrogram2DCNNClassifier(nn.Module):
    """
    Pretrained torchvision 2D-CNN (ResNet18) taking raw [B, 1, L_raw] waveforms,
    extracting 3-channel [Log-Mel, Delta, Delta-Delta] internally, and applying
    masked mean+max temporal pooling so zero-padded tails don't distort predictions.
    """
    def __init__(
        self,
        num_classes: int = 2,
        backbone: str = "resnet18",
        pretrained: bool = True,
        dropout: float = 0.3,
        sample_rate: int = 2000,
        n_fft: int = 256,
        hop_length: int = 64,
        n_mels: int = 64,
    ):
        super().__init__()
        self.config = {
            "num_classes": num_classes,
            "backbone": backbone,
            "pretrained": False,  # weights are loaded from checkpoint on reload
            "dropout": dropout,
            "sample_rate": sample_rate,
            "n_fft": n_fft,
            "hop_length": hop_length,
            "n_mels": n_mels,
        }
        self.frontend = InternalLogMelFrontend(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
        )

        if backbone == "resnet18":
            weights = None
            if pretrained:
                try:
                    weights = tv_models.ResNet18_Weights.DEFAULT
                except Exception:
                    weights = None
            try:
                net = tv_models.resnet18(weights=weights)
            except Exception:
                net = tv_models.resnet18(weights=None)
            self.encoder = nn.Sequential(
                net.conv1,
                net.bn1,
                net.relu,
                net.maxpool,
                net.layer1,
                net.layer2,
                net.layer3,
                net.layer4,
            )
            feat_dim = 512
        else:
            raise ValueError(f"Unsupported backbone='{backbone}'. Expected 'resnet18'.")

        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(feat_dim * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat, valid_mask = self.frontend(x)  # [B, 3, n_mels, T], [B, T]
        h = self.encoder(feat)               # [B, C, F', T']
        h = h.mean(dim=2)                    # [B, C, T'] (average over frequency)

        # Downsample valid_mask to T'
        t_out = h.size(-1)
        valid_frac = valid_mask.float().mean(dim=-1, keepdim=True)  # [B, 1]
        valid_t = (valid_frac * t_out).ceil().long().clamp(1, t_out)
        t_idx = torch.arange(t_out, device=h.device).unsqueeze(0)
        mask_t = (t_idx < valid_t).unsqueeze(1)  # [B, 1, T']

        # Masked mean + masked max pooling over time
        mask_f = mask_t.float()
        h_mean = (h * mask_f).sum(dim=-1) / mask_f.sum(dim=-1).clamp(min=1.0)
        h_max = h.masked_fill(~mask_t, -1e4).max(dim=-1).values

        pooled = torch.cat([h_mean, h_max], dim=-1)  # [B, 2*C]
        return self.head(pooled)

    @classmethod
    def from_checkpoint(cls, checkpoint_path, device=None):
        map_location = device if device is not None else "cpu"
        ckpt = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
        cfg = dict(ckpt["model_config"])
        cfg["pretrained"] = False
        model = cls(**cfg)
        if device is not None:
            model = model.to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        return model, ckpt


# ==============================================================================
# 2. Bidirectional Complex S4D Layer & Log-Mel SSM Classifier
# ==============================================================================
class BiS4DComplexLayer(nn.Module):
    """
    Bidirectional Complex Diagonal State Space Model (S4D-Lin style):
      A = -exp(log_A_real) + i * A_imag
    Complex eigenvalues allow damped sinusoidal impulse responses (frequency resonance),
    and running forward + backward captures full non-causal context over heart cycles.
    """
    def __init__(self, d_model: int, d_state: int = 32):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state

        # Forward + backward SSM parameters (2 * d_model channels internally, combined at output)
        log_a_real = torch.log(0.5 * torch.ones(d_state, dtype=torch.float32))
        a_imag = torch.pi * torch.arange(d_state, dtype=torch.float32)

        self.log_A_real_f = nn.Parameter(log_a_real.repeat(d_model, 1))
        self.A_imag_f = nn.Parameter(a_imag.repeat(d_model, 1))
        self.C_real_f = nn.Parameter(torch.randn(d_model, d_state) * (1.0 / d_state) ** 0.5)
        self.C_imag_f = nn.Parameter(torch.randn(d_model, d_state) * (1.0 / d_state) ** 0.5)
        self.log_dt_f = nn.Parameter(torch.empty(d_model).uniform_(-4.6, -2.3))

        self.log_A_real_b = nn.Parameter(log_a_real.repeat(d_model, 1))
        self.A_imag_b = nn.Parameter(a_imag.repeat(d_model, 1))
        self.C_real_b = nn.Parameter(torch.randn(d_model, d_state) * (1.0 / d_state) ** 0.5)
        self.C_imag_b = nn.Parameter(torch.randn(d_model, d_state) * (1.0 / d_state) ** 0.5)
        self.log_dt_b = nn.Parameter(torch.empty(d_model).uniform_(-4.6, -2.3))

        self.D = nn.Parameter(torch.randn(d_model))

    @staticmethod
    def _fft_conv_complex(x, log_a_real, a_imag, c_real, c_imag, log_dt):
        # x: [B, D, L] in float32
        _, _, L = x.shape
        dt = torch.exp(log_dt).unsqueeze(-1)  # [D, 1]
        a_complex = -torch.exp(log_a_real) + 1j * a_imag  # [D, N]
        c_complex = torch.complex(c_real, c_imag)          # [D, N]

        t = torch.arange(L, device=x.device, dtype=torch.float32).view(1, 1, L)
        dt_a = (a_complex * dt).unsqueeze(-1)              # [D, N, 1]
        # Real-valued impulse response from complex conjugate pairs: 2 * Re(sum_n C_n * dt * exp(dt * A_n * t))
        kernel = 2.0 * torch.real(
            torch.sum((c_complex * dt).unsqueeze(-1) * torch.exp(dt_a * t), dim=1)
        )  # [D, L]

        n_fft = 2 * L
        x_f = torch.fft.rfft(x, n=n_fft)
        k_f = torch.fft.rfft(kernel, n=n_fft)
        return torch.fft.irfft(x_f * k_f, n=n_fft)[..., :L]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Force float32 for complex exponentials & FFTs under AMP
        orig_dtype = x.dtype
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_f32 = x.float()
            y_fwd = self._fft_conv_complex(
                x_f32, self.log_A_real_f, self.A_imag_f, self.C_real_f, self.C_imag_f, self.log_dt_f
            )
            y_bwd = torch.flip(
                self._fft_conv_complex(
                    torch.flip(x_f32, dims=[-1]),
                    self.log_A_real_b,
                    self.A_imag_b,
                    self.C_real_b,
                    self.C_imag_b,
                    self.log_dt_b,
                ),
                dims=[-1],
            )
            y = 0.5 * (y_fwd + y_bwd) + x_f32 * self.D.unsqueeze(-1)
        return y.to(orig_dtype)


class BiComplexSSMBlock(nn.Module):
    def __init__(self, d_model: int, d_state: int = 32, ffn_expansion: int = 2, dropout: float = 0.2):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ssm = BiS4DComplexLayer(d_model=d_model, d_state=d_state)
        self.act = nn.GELU()
        hidden = d_model * ffn_expansion
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x_norm = self.norm(x.transpose(1, 2)).transpose(1, 2)
        y = self.act(self.ssm(x_norm))
        y = self.ffn(y.transpose(1, 2)).transpose(1, 2)
        return residual + y


class LogMelBiComplexSSMClassifier(nn.Module):
    """
    Takes raw [B, 1, L_raw] waveforms, computes 3-channel [Log-Mel, Delta, Delta-Delta]
    internally, processes the sequence with Bidirectional Complex S4D blocks, and pools
    with MaskedAttentivePooling.
    """
    def __init__(
        self,
        num_classes: int = 2,
        d_model: int = 128,
        num_layers: int = 3,
        d_state: int = 32,
        ffn_expansion: int = 2,
        dropout: float = 0.2,
        sample_rate: int = 2000,
        n_fft: int = 256,
        hop_length: int = 64,
        n_mels: int = 64,
    ):
        super().__init__()
        self.config = {
            "num_classes": num_classes,
            "d_model": d_model,
            "num_layers": num_layers,
            "d_state": d_state,
            "ffn_expansion": ffn_expansion,
            "dropout": dropout,
            "sample_rate": sample_rate,
            "n_fft": n_fft,
            "hop_length": hop_length,
            "n_mels": n_mels,
        }
        self.frontend = InternalLogMelFrontend(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
        )
        # Local 1D conv projection over [3 * n_mels, T] -> [d_model, T]
        self.in_proj = nn.Sequential(
            nn.Conv1d(3 * n_mels, d_model, kernel_size=3, padding=1),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([
            BiComplexSSMBlock(
                d_model=d_model,
                d_state=d_state,
                ffn_expansion=ffn_expansion,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])
        self.pool = MaskedAttentivePooling(d_model)
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat, valid_mask = self.frontend(x)          # [B, 3, n_mels, T], [B, T]
        b, c, f, t = feat.shape
        h = self.in_proj(feat.reshape(b, c * f, t))  # [B, d_model, T]

        for block in self.blocks:
            h = block(h)

        pooled = self.pool(h, mask=valid_mask)       # [B, d_model]
        return self.classifier(self.norm(pooled))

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
# 3. Heterogeneous Hybrid Ensemble (2D-CNN + Log-Mel Complex SSM + Raw SSMs)
# ==============================================================================
_MODEL_REGISTRY = {
    "AudioSSMClassifier": AudioSSMClassifier,
    "Spectrogram2DCNNClassifier": Spectrogram2DCNNClassifier,
    "LogMelBiComplexSSMClassifier": LogMelBiComplexSSMClassifier,
}


class HybridMetaEnsemble(nn.Module):
    """
    Combines heterogeneous frozen experts (e.g. Spectrogram2DCNNClassifier,
    LogMelBiComplexSSMClassifier, and raw-waveform AudioSSMClassifier models)
    with either a learned Linear stacker or an input-dependent Gated router.
    """
    def __init__(
        self,
        models: list[nn.Module],
        num_classes: int = 2,
        meta_type: str = "linear",
        gate_hidden: int = 32,
        model_names: list[str] | None = None,
    ):
        super().__init__()
        if meta_type not in ("linear", "gated"):
            raise ValueError(f"Unsupported meta_type='{meta_type}'. Expected 'linear' or 'gated'.")

        self.models = nn.ModuleList(models)
        self.num_models = len(models)
        self.num_classes = num_classes
        self.meta_type = meta_type
        self.gate_hidden = gate_hidden
        self.model_names = model_names or [f"expert_{i}" for i in range(self.num_models)]

        in_features = self.num_models * self.num_classes
        if meta_type == "linear":
            self.meta = nn.Linear(in_features, num_classes)
        else:
            self.gate = nn.Sequential(
                nn.Linear(in_features, gate_hidden),
                nn.GELU(),
                nn.Linear(gate_hidden, self.num_models),
            )
            self.out_bias = nn.Parameter(torch.zeros(num_classes))

        for m in self.models:
            m.eval()
            for p in m.parameters():
                p.requires_grad = False

    def extract_expert_logits(self, x: torch.Tensor) -> torch.Tensor:
        outputs = []
        for m in self.models:
            m.eval()
            with torch.no_grad():
                outputs.append(m(x))
        return torch.stack(outputs, dim=1)  # [B, M, C]

    def combine_logits(self, expert_logits: torch.Tensor, expert_dropout: float = 0.0) -> torch.Tensor:
        if self.training and expert_dropout > 0.0:
            keep_prob = 1.0 - expert_dropout
            mask = (torch.rand(expert_logits.size(0), self.num_models, 1, device=expert_logits.device) < keep_prob).float()
            all_zero = (mask.sum(dim=1, keepdim=True) == 0)
            mask = torch.where(all_zero, torch.ones_like(mask), mask)
            expert_logits = expert_logits * mask / keep_prob

        flat = expert_logits.reshape(expert_logits.size(0), -1)
        if self.meta_type == "linear":
            return self.meta(flat)

        weights = torch.softmax(self.gate(flat), dim=-1)  # [B, M]
        return (expert_logits * weights.unsqueeze(-1)).sum(dim=1) + self.out_bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.combine_logits(self.extract_expert_logits(x))

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x).argmax(dim=-1)

    def save_checkpoint(self, path, extra: dict | None = None):
        payload = {
            "meta_type": self.meta_type,
            "num_classes": self.num_classes,
            "gate_hidden": self.gate_hidden,
            "model_names": self.model_names,
            "expert_specs": [
                {"class_name": m.__class__.__name__, "config": getattr(m, "config", None)}
                for m in self.models
            ],
            "state_dict": self.state_dict(),
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    @classmethod
    def from_checkpoint(cls, checkpoint_path, device=None):
        map_location = device if device is not None else "cpu"
        ckpt = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
        models = []
        for spec in ckpt["expert_specs"]:
            klass = _MODEL_REGISTRY[spec["class_name"]]
            cfg = dict(spec["config"])
            if "pretrained" in cfg:
                cfg["pretrained"] = False
            models.append(klass(**cfg))
        ensemble = cls(
            models=models,
            num_classes=ckpt["num_classes"],
            meta_type=ckpt["meta_type"],
            gate_hidden=ckpt.get("gate_hidden", 32),
            model_names=ckpt.get("model_names"),
        )
        ensemble.load_state_dict(ckpt["state_dict"])
        if device is not None:
            ensemble = ensemble.to(device)
        ensemble.eval()
        return ensemble, ckpt
