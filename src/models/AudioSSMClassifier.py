import torch
import torch.nn as nn


# ==============================================================================
# Minimal Diagonal State Space Model (S4D-Real) Layer
# ==============================================================================
class S4DRealLayer(nn.Module):
    """
    Diagonal State Space Model (SSM) layer implemented in pure PyTorch using FFT convolution.
    Continuous-time state equation: h'(t) = A h(t) + B x(t), y(t) = C h(t) + D x(t)
    """
    def __init__(self, d_model: int, d_state: int = 64):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state

        # Initialize A to linearly spaced negative values (ensures stability/decay)
        log_A = torch.log(0.5 + torch.arange(d_state, dtype=torch.float32))
        self.log_A = nn.Parameter(log_A.repeat(d_model, 1))

        # Parameters B, C, D and step-size dt
        self.B = nn.Parameter(torch.randn(d_model, d_state) * (2.0 / d_state)**0.5)
        self.C = nn.Parameter(torch.randn(d_model, d_state) * (2.0 / d_state)**0.5)
        self.D = nn.Parameter(torch.randn(d_model))
        self.log_dt = nn.Parameter(torch.log(torch.tensor(0.001)).repeat(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, d_model, L]
        B, D, L = x.shape
        dt = torch.exp(self.log_dt).unsqueeze(-1)  # [D, 1]
        A = -torch.exp(self.log_A)                 # [D, N]

        # Calculate impulse response kernel: K(t) = sum_n (C_n * B_n * dt * exp(A_n * dt * t))
        decay = (A * dt).unsqueeze(-1)             # [D, N, 1]
        t = torch.arange(L, device=x.device, dtype=torch.float32).view(1, 1, L)
        CB_dt = (self.C * self.B * dt).unsqueeze(-1)

        # SSM Convolution Kernel: [D, L]
        kernel = torch.sum(CB_dt * torch.exp(decay * t), dim=1)

        # FFT Convolution (O(L log L))
        n_fft = 2 * L
        x_f = torch.fft.rfft(x, n=n_fft)
        k_f = torch.fft.rfft(kernel, n=n_fft)
        y = torch.fft.irfft(x_f * k_f, n=n_fft)[..., :L]

        # Direct feedthrough (skip connection)
        return y + x * self.D.unsqueeze(-1)


class SSMBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        dropout: float = 0.1,
        ffn_expansion: int = 1,
    ):
        super().__init__()
        self.ffn_expansion = ffn_expansion
        self.norm = nn.LayerNorm(d_model)
        self.ssm = S4DRealLayer(d_model, d_state=d_state)
        self.act = nn.GELU()
        if ffn_expansion == 1:
            self.linear = nn.Linear(d_model, d_model)
        else:
            hidden_dim = d_model * ffn_expansion
            self.ffn = nn.Sequential(
                nn.Linear(d_model, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, d_model),
            )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [B, d_model, L]
        residual = x
        x_norm = self.norm(x.transpose(1, 2)).transpose(1, 2)
        y = self.ssm(x_norm)
        y = self.act(y)
        y_t = y.transpose(1, 2)
        y_t = self.linear(y_t) if self.ffn_expansion == 1 else self.ffn(y_t)
        y = self.dropout(y_t.transpose(1, 2))
        return residual + y


class MaskedAttentivePooling(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Tanh(),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: [B, d_model, L], mask: [B, L] boolean (True = valid, False = padding)
        x_t = x.transpose(1, 2)  # [B, L, d_model]
        scores = self.attn(x_t).squeeze(-1)  # [B, L]
        if mask is not None:
            scores = scores.masked_fill(~mask, -1e4)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)  # [B, L, 1]
        return (x_t * weights).sum(dim=1)  # [B, d_model]


# ==============================================================================
# Audio SSM Classifier
# ==============================================================================
class AudioSSMClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int = 2,
        d_model: int = 64,
        num_layers: int = 2,
        d_state: int = 32,
        ffn_expansion: int = 1,
        stem_channels: int = 32,
        pooling_type: str = "mean",
        dropout: float = 0.1,
    ):
        super().__init__()
        if pooling_type not in ("mean", "attentive"):
            raise ValueError(f"Unsupported pooling_type='{pooling_type}'. Expected 'mean' or 'attentive'.")

        self.pooling_type = pooling_type
        self.config = {
            "num_classes": num_classes,
            "d_model": d_model,
            "num_layers": num_layers,
            "d_state": d_state,
            "ffn_expansion": ffn_expansion,
            "stem_channels": stem_channels,
            "pooling_type": pooling_type,
            "dropout": dropout,
        }

        # 1D Conv Stem: Downsamples raw audio by 32x (Stride 8 * 4 = 32)
        # e.g., 71,332 samples -> ~2,229 steps; 244,000 -> ~7,625 steps
        self.conv_stem = nn.Sequential(
            nn.Conv1d(1, stem_channels, kernel_size=15, stride=8, padding=7),
            nn.BatchNorm1d(stem_channels),
            nn.GELU(),
            nn.Conv1d(stem_channels, d_model, kernel_size=7, stride=4, padding=3),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )

        # Stacked SSM blocks
        self.ssm_layers = nn.ModuleList([
            SSMBlock(
                d_model=d_model,
                d_state=d_state,
                dropout=dropout,
                ffn_expansion=ffn_expansion,
            )
            for _ in range(num_layers)
        ])

        # Pooling & Classification head
        if pooling_type == "attentive":
            self.pool = MaskedAttentivePooling(d_model)
        else:
            self.pool = None

        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, num_classes)

    @staticmethod
    def _compute_stem_valid_mask(x_raw: torch.Tensor, downsampled_len: int) -> torch.Tensor:
        """
        Infers valid (non-zero-padded) sequence lengths from raw waveforms [B, 1, L_raw]
        and maps them through the 32x conv_stem downsampling to [B, downsampled_len].
        """
        non_zero = x_raw.abs().sum(dim=1) > 0  # [B, L_raw]
        idx = torch.arange(x_raw.size(-1), device=x_raw.device).unsqueeze(0)
        has_signal = non_zero.any(dim=-1, keepdim=True)
        last_idx = (non_zero.long() * (idx + 1)).max(dim=-1, keepdim=True).values
        valid_raw_len = torch.where(has_signal, last_idx, torch.full_like(last_idx, x_raw.size(-1)))

        # Conv1 (k=15, s=8, p=7) -> Conv2 (k=7, s=4, p=3)
        l1 = torch.div(valid_raw_len - 1, 8, rounding_mode="floor") + 1
        l2 = torch.div(l1 - 1, 4, rounding_mode="floor") + 1
        valid_l2 = l2.clamp(min=1, max=downsampled_len)

        step_idx = torch.arange(downsampled_len, device=x_raw.device).unsqueeze(0)
        return step_idx < valid_l2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 1, L_raw]
        valid_mask = self._compute_stem_valid_mask(x, (x.size(-1) - 1) // 8 // 4 + 1) if self.pool is not None else None

        x = self.conv_stem(x)  # [B, d_model, L_downsampled]

        for layer in self.ssm_layers:
            x = layer(x)

        if self.pool is not None:
            x = self.pool(x, mask=valid_mask[:, :x.size(-1)])  # [B, d_model]
        else:
            # Global average pooling over the temporal dimension
            x = x.mean(dim=-1)  # [B, d_model]

        x = self.norm(x)
        return self.classifier(x)

    @staticmethod
    def infer_config_from_state_dict(state_dict: dict) -> dict:
        """
        Infers architecture hyperparameters from a legacy state_dict that was saved
        before `model_config` was stored in checkpoints.
        """
        stem_channels = int(state_dict["conv_stem.0.weight"].shape[0])
        d_model = int(state_dict["conv_stem.3.weight"].shape[0])
        num_classes = int(state_dict["classifier.weight"].shape[0])

        layer_indices = {
            int(k.split(".")[1])
            for k in state_dict
            if k.startswith("ssm_layers.")
        }
        num_layers = len(layer_indices)
        d_state = int(state_dict["ssm_layers.0.ssm.log_A"].shape[1]) if num_layers > 0 else 32

        if "ssm_layers.0.ffn.0.weight" in state_dict:
            ffn_expansion = int(state_dict["ssm_layers.0.ffn.0.weight"].shape[0]) // d_model
        else:
            ffn_expansion = 1

        pooling_type = "attentive" if any(k.startswith("pool.") for k in state_dict) else "mean"

        return {
            "num_classes": num_classes,
            "d_model": d_model,
            "num_layers": num_layers,
            "d_state": d_state,
            "ffn_expansion": ffn_expansion,
            "stem_channels": stem_channels,
            "pooling_type": pooling_type,
        }

    @classmethod
    def from_checkpoint(cls, checkpoint_path, device=None):
        """
        Loads an AudioSSMClassifier directly from a saved checkpoint without needing
        to manually pass d_model, num_layers, etc. Returns (model, checkpoint).
        """
        map_location = device if device is not None else "cpu"
        checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
        state_dict = checkpoint["model_state_dict"]
        model_config = checkpoint.get("model_config") or cls.infer_config_from_state_dict(state_dict)

        model = cls(**model_config)
        if device is not None:
            model = model.to(device)
        model.load_state_dict(state_dict)
        model.eval()
        return model, checkpoint


class BaggedAudioSSMClassifier(nn.Module):
    """
    Bagging ensemble of multiple small AudioSSMClassifier models (e.g., one per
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
        # Sum outputs across all models -> [B, num_classes]
        return torch.stack(outputs, dim=0).sum(dim=0)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x).argmax(dim=-1)

    @classmethod
    def from_checkpoints(cls, checkpoint_paths, device=None, combine: str = "logits"):
        models = []
        checkpoints = []
        for path in checkpoint_paths:
            model, ckpt = AudioSSMClassifier.from_checkpoint(path, device=device)
            models.append(model)
            checkpoints.append(ckpt)
        ensemble = cls(models, combine=combine)
        if device is not None:
            ensemble = ensemble.to(device)
        ensemble.eval()
        return ensemble, checkpoints


class StackedAudioSSMClassifier(nn.Module):
    """
    Stacking / Gated ensemble over multiple small AudioSSMClassifier experts
    (e.g., 6 single-subset models a..f + 5 group models).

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
            # Ensure at least one expert stays active per sample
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
        models = [AudioSSMClassifier(**cfg) for cfg in ckpt["expert_configs"]]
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
