import torch
import torch.nn as nn

from .Simple2DCNNClassifier import Selectable2DTransform, Simple2DCNNClassifier
from .SimpleSSMClassifier import MinimalRealSSM, SimpleSSMClassifier


class SimpleGatedHybridClassifier(nn.Module):
    """
    Micro 2-branch multimodal hybrid (~2.6k parameters, 8 layers total):
      - 1D Temporal Branch: SimpleSSMClassifier (830 params, 3 feature layers)
      - 2D Spectral Branch: Simple2DCNNClassifier (1,436 params, 3 feature layers)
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
        ssm_stem_channels: int = 6,
        ssm_d_model: int = 8,
        ssm_d_state: int = 8,
        cnn_channels: tuple[int, int, int] = (4, 8, 12),
        gate_hidden: int = 8,
        dropout: float = 0.10,
        modality_dropout: float = 0.15,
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


__all__ = [
    "MinimalRealSSM",
    "Selectable2DTransform",
    "Simple2DCNNClassifier",
    "SimpleGatedHybridClassifier",
    "SimpleSSMClassifier",
]
