import torch
import torch.nn as nn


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


class MinimalRealSSM(nn.Module):
    """
    Minimal purely-real diagonal continuous-time State Space Layer:
      h'(t) = -exp(log_A) h(t) + B x(t),   y(t) = C h(t) + D x(t)
    Evaluated via O(L log L) causal FFT convolution with multi-timescale dt init.
    """
    def __init__(self, d_model: int = 8, d_state: int = 8):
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
    Micro 1D raw-waveform SSM classifier (830 parameters, 4 layers):
      Layer 1: Conv1d(1 -> 6, k=15, s=8) + BN + GELU
      Layer 2: Conv1d(6 -> 8, k=7, s=4) + BN + GELU
      Layer 3: Pre-LayerNorm + MinimalRealSSM(8, 8) + GELU + Linear(8 -> 8) + Residual
      Layer 4: Masked Mean+Max Temporal Pooling -> LayerNorm(16) -> Linear(16 -> 2)
    """
    def __init__(
        self,
        num_classes: int = 2,
        stem_channels: int = 6,
        d_model: int = 8,
        d_state: int = 8,
        dropout: float = 0.10,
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


class BaggedSimpleSSMClassifier(nn.Module):
    """
    Bagging ensemble of multiple SimpleSSMClassifier models (e.g., one per
    PhysioNet subset training-a..training-f). Sums their outputs at inference
    and predicts the class via argmax.
    """
    def __init__(self, models: list[nn.Module], combine: str = "logits"):
        super().__init__()
        if combine not in ("logits", "probs"):
            raise ValueError(f"Unsupported combine='{combine}'. Expected 'logits' or 'probs'.")
        self.models = nn.ModuleList(models)
        self.combine = combine

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = []
        for model in self.models:
            out = model(x)
            if self.combine == "probs":
                out = torch.softmax(out, dim=-1)
            outputs.append(out)
        return torch.stack(outputs, dim=0).sum(dim=0)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x).argmax(dim=-1)

    @classmethod
    def from_checkpoints(cls, checkpoint_paths, device=None, combine: str = "logits"):
        models = []
        checkpoints = []
        for path in checkpoint_paths:
            model, ckpt = SimpleSSMClassifier.from_checkpoint(path, device=device)
            models.append(model)
            checkpoints.append(ckpt)
        ensemble = cls(models, combine=combine)
        if device is not None:
            ensemble = ensemble.to(device)
        ensemble.eval()
        return ensemble, checkpoints


class StackedSimpleSSMClassifier(nn.Module):
    """
    Stacking / Gated ensemble over multiple SimpleSSMClassifier experts
    (e.g., 6 single-subset models a..f + 5 hard-group models).

    - meta_type="linear": concatenates all experts' logits [B, M * C] and applies
      a learned nn.Linear(M * C, C) to weight experts & correct class-prior bias.
    - meta_type="gated": learns an input-dependent router over the experts' logits
      to assign per-sample relevance weights softmax(gate(logits)) -> [B, M],
      then combines expert logits with those sample-specific weights (+ learnable bias).
    """
    def __init__(
        self,
        models: list[nn.Module],
        num_classes: int = 2,
        meta_type: str = "linear",
        gate_hidden: int = 32,
        freeze_experts: bool = True,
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
        self.model_names = model_names or [f"model_{i}" for i in range(self.num_models)]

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

        if freeze_experts:
            self.freeze_experts()

    def freeze_experts(self):
        for model in self.models:
            model.eval()
            for p in model.parameters():
                p.requires_grad = False

    def extract_expert_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Runs all base experts and returns stacked logits of shape [B, M, C]."""
        expert_logits = []
        for model in self.models:
            model.eval()
            with torch.no_grad():
                expert_logits.append(model(x))
        return torch.stack(expert_logits, dim=1)  # [B, M, C]

    def combine_logits(self, expert_logits: torch.Tensor, expert_dropout: float = 0.0) -> torch.Tensor:
        """
        Combines precomputed [B, M, C] expert logits into final [B, C] logits.
        Optionally drops random experts during meta-training to prevent collapsing
        onto a single expert.
        """
        if self.training and expert_dropout > 0.0:
            keep_prob = 1.0 - expert_dropout
            mask = (torch.rand(expert_logits.size(0), self.num_models, 1, device=expert_logits.device) < keep_prob).float()
            all_zero = (mask.sum(dim=1, keepdim=True) == 0)
            mask = torch.where(all_zero, torch.ones_like(mask), mask)
            expert_logits = expert_logits * mask / keep_prob

        flat = expert_logits.reshape(expert_logits.size(0), -1)  # [B, M * C]
        if self.meta_type == "linear":
            return self.meta(flat)

        weights = torch.softmax(self.gate(flat), dim=-1)  # [B, M]
        weighted_logits = (expert_logits * weights.unsqueeze(-1)).sum(dim=1)  # [B, C]
        return weighted_logits + self.out_bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        expert_logits = self.extract_expert_logits(x)
        return self.combine_logits(expert_logits)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x).argmax(dim=-1)

    def save_checkpoint(self, path, extra: dict | None = None):
        payload = {
            "meta_type": self.meta_type,
            "num_classes": self.num_classes,
            "gate_hidden": self.gate_hidden,
            "model_names": self.model_names,
            "expert_configs": [getattr(m, "config", None) for m in self.models],
            "state_dict": self.state_dict(),
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    @classmethod
    def from_checkpoint(cls, checkpoint_path, device=None):
        map_location = device if device is not None else "cpu"
        ckpt = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
        models = [SimpleSSMClassifier(**cfg) for cfg in ckpt["expert_configs"]]
        ensemble = cls(
            models=models,
            num_classes=ckpt["num_classes"],
            meta_type=ckpt["meta_type"],
            gate_hidden=ckpt.get("gate_hidden", 32),
            freeze_experts=True,
            model_names=ckpt.get("model_names"),
        )
        ensemble.load_state_dict(ckpt["state_dict"])
        if device is not None:
            ensemble = ensemble.to(device)
        ensemble.eval()
        return ensemble, ckpt
