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
    def __init__(self, d_model: int, d_state: int = 64, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ssm = S4DRealLayer(d_model, d_state=d_state)
        self.act = nn.GELU()
        self.linear = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [B, d_model, L]
        residual = x
        x_norm = self.norm(x.transpose(1, 2)).transpose(1, 2)
        y = self.ssm(x_norm)
        y = self.act(y)
        y = self.linear(y.transpose(1, 2)).transpose(1, 2)
        y = self.dropout(y)
        return residual + y


# ==============================================================================
# Audio SSM Classifier
# ==============================================================================
class AudioSSMClassifier(nn.Module):
    def __init__(self, num_classes: int = 2, d_model: int = 64, num_layers: int = 2):
        super().__init__()

        # 1D Conv Stem: Downsamples raw audio by 32x (Stride 8 * 4 = 32)
        # e.g., 71,332 samples -> ~2,229 steps; 244,000 -> ~7,625 steps
        self.conv_stem = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=15, stride=8, padding=7),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, d_model, kernel_size=7, stride=4, padding=3),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )

        # Stacked SSM blocks
        self.ssm_layers = nn.ModuleList([
            SSMBlock(d_model=d_model, d_state=32) for _ in range(num_layers)
        ])

        # Classification head
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 1, L_raw]
        x = self.conv_stem(x)  # [B, d_model, L_downsampled]

        for layer in self.ssm_layers:
            x = layer(x)

        # Global average pooling over the temporal dimension
        x = x.mean(dim=-1)     # [B, d_model]
        x = self.norm(x)
        return self.classifier(x)
