import torch
import torch.nn as nn

from .SimpleHybridClassifier import Simple2DCNNClassifier, SimpleSSMClassifier


# All 14 modality combinations:
#   - 7 hybrid combinations: Simple SSM + all non-empty subsets of {MFCC, Log-Mel, Mel}
#   - 7 CNN-only combinations (without SSM): all non-empty subsets of {MFCC, Log-Mel, Mel}
COMBO_BRANCHES: dict[str, list[str]] = {
    # --- With Simple SSM (7 combinations) ---
    "ssm_mfcc": ["ssm_raw", "cnn_mfcc"],
    "ssm_log_mel": ["ssm_raw", "cnn_log_mel"],
    "ssm_mel": ["ssm_raw", "cnn_mel"],
    "ssm_mfcc_log_mel": ["ssm_raw", "cnn_mfcc", "cnn_log_mel"],
    "ssm_mfcc_mel": ["ssm_raw", "cnn_mfcc", "cnn_mel"],
    "ssm_log_mel_mel": ["ssm_raw", "cnn_log_mel", "cnn_mel"],
    "ssm_all_3": ["ssm_raw", "cnn_mfcc", "cnn_log_mel", "cnn_mel"],
    # --- CNN-only without SSM (7 combinations) ---
    "cnn_mfcc": ["cnn_mfcc"],
    "cnn_log_mel": ["cnn_log_mel"],
    "cnn_mel": ["cnn_mel"],
    "cnn_mfcc_log_mel": ["cnn_mfcc", "cnn_log_mel"],
    "cnn_mfcc_mel": ["cnn_mfcc", "cnn_mel"],
    "cnn_log_mel_mel": ["cnn_log_mel", "cnn_mel"],
    "cnn_all_3": ["cnn_mfcc", "cnn_log_mel", "cnn_mel"],
}


class MultiBranchGatedHybridClassifier(nn.Module):
    """
    Flexible lightweight K-branch multimodal gated hybrid supporting any combination of:
      - "ssm_raw":     SimpleSSMClassifier (~9.7k params, 1D raw-waveform real SSM)
      - "cnn_mfcc":    Simple2DCNNClassifier (~19.5k params, 2D-CNN on MFCC + deltas)
      - "cnn_log_mel": Simple2DCNNClassifier (~19.5k params, 2D-CNN on Log-Mel + deltas)
      - "cnn_mel":     Simple2DCNNClassifier (~19.5k params, 2D-CNN on Mel spectrogram + deltas)

    A compact 2-layer Gated Router inspects all branches' pooled features & logits
    and produces per-sample relevance weights [g_1(x), ..., g_K(x)] = softmax(router(x))
    plus a cross-modal refinement residual.
    """
    SUPPORTED_BRANCHES = ("ssm_raw", "cnn_mfcc", "cnn_log_mel", "cnn_mel")

    def __init__(
        self,
        branches: list[str] | tuple[str, ...] = ("ssm_raw", "cnn_log_mel"),
        num_classes: int = 2,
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
        branches = list(branches)
        if not branches:
            raise ValueError("`branches` must contain at least one branch name.")
        for b in branches:
            if b not in self.SUPPORTED_BRANCHES:
                raise ValueError(
                    f"Unsupported branch '{b}'. Expected one of {self.SUPPORTED_BRANCHES}."
                )

        self.branch_names = branches
        self.num_branches = len(branches)
        self.num_classes = num_classes
        self.modality_dropout = modality_dropout

        self.config = {
            "branches": branches,
            "num_classes": num_classes,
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

        branch_modules = {}
        total_feat_dim = 0
        for b in branches:
            if b == "ssm_raw":
                mod = SimpleSSMClassifier(
                    num_classes=num_classes,
                    stem_channels=ssm_stem_channels,
                    d_model=ssm_d_model,
                    d_state=ssm_d_state,
                    dropout=min(dropout, 0.15),
                )
            else:
                tr_type = b.removeprefix("cnn_")  # "mfcc", "log_mel", or "mel"
                mod = Simple2DCNNClassifier(
                    num_classes=num_classes,
                    transform_type=tr_type,
                    sample_rate=sample_rate,
                    n_fft=n_fft,
                    hop_length=hop_length,
                    n_bins=n_bins,
                    use_deltas=use_deltas,
                    channels=tuple(cnn_channels),
                    dropout=dropout,
                )
            branch_modules[b] = mod
            total_feat_dim += mod.feat_dim

        self.branches = nn.ModuleDict(branch_modules)

        router_in = total_feat_dim + self.num_branches * num_classes
        self.router_fc = nn.Sequential(
            nn.Linear(router_in, gate_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.router_gate = nn.Linear(gate_hidden, self.num_branches)
        self.router_refine = nn.Linear(gate_hidden, num_classes)

    def forward_with_details(self, x: torch.Tensor) -> dict:
        feats_list = []
        logits_list = []
        branch_logits = {}

        for name in self.branch_names:
            feat, log = self.branches[name].extract_features_and_logits(x)
            feats_list.append(feat)
            logits_list.append(log)
            branch_logits[name] = log

        stacked_logits = torch.stack(logits_list, dim=1)  # [B, K, C]
        router_in = torch.cat(feats_list + logits_list, dim=-1)
        h_r = self.router_fc(router_in)
        gates = torch.softmax(self.router_gate(h_r), dim=-1)  # [B, K]
        refine = self.router_refine(h_r)                       # [B, C]

        fused_logits = (stacked_logits * gates.unsqueeze(-1)).sum(dim=1) + 0.5 * refine

        if self.training and self.modality_dropout > 0.0 and self.num_branches > 1:
            # Per-sample modality dropout: with prob `modality_dropout`, route through
            # a single randomly chosen branch so every modality stays sharp on its own.
            bsz = x.size(0)
            drop_mask = torch.rand(bsz, 1, device=x.device) < self.modality_dropout
            rand_idx = torch.randint(0, self.num_branches, (bsz,), device=x.device)
            single_logits = stacked_logits[torch.arange(bsz, device=x.device), rand_idx]
            logits = torch.where(drop_mask, single_logits, fused_logits)
        else:
            logits = fused_logits

        return {
            "logits": logits,
            "fused_logits": fused_logits,
            "branch_logits": branch_logits,
            "stacked_logits": stacked_logits,
            "gates": gates,
            "branch_names": self.branch_names,
        }

    def forward_ablation(self, x: torch.Tensor, active_branches: list[str]) -> torch.Tensor:
        """
        Evaluates the trained model keeping only `active_branches` (re-normalizing
        the learned router gates over the active subset). Useful for Leave-One-Modality-Out
        and single-modality profit measurement.
        """
        det = self.forward_with_details(x)
        if len(active_branches) == 1:
            return det["branch_logits"][active_branches[0]]
        if set(active_branches) == set(self.branch_names):
            return det["fused_logits"]

        idx = [self.branch_names.index(b) for b in active_branches]
        sub_logits = det["stacked_logits"][:, idx, :]  # [B, K_sub, C]
        sub_gates = det["gates"][:, idx]               # [B, K_sub]
        sub_gates = sub_gates / sub_gates.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        return (sub_logits * sub_gates.unsqueeze(-1)).sum(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_details(x)["logits"]

    def branch_param_counts(self) -> dict[str, int]:
        counts = {
            name: sum(p.numel() for p in self.branches[name].parameters())
            for name in self.branch_names
        }
        router_params = (
            sum(p.numel() for p in self.router_fc.parameters())
            + sum(p.numel() for p in self.router_gate.parameters())
            + sum(p.numel() for p in self.router_refine.parameters())
        )
        counts["gated_router"] = router_params
        counts["TOTAL"] = sum(p.numel() for p in self.parameters())
        return counts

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
