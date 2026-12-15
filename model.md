# AudioSSMClassifier — Architecture & Parameter Graph

Source: `src/models/AudioSSMClassifier.py`  
Configuration shown in the graph: **Optuna best / trained checkpoint (`checkpoints/best_model.pt`)** with `num_classes=2`, `d_model=32`, `num_layers=2`, `d_state=32` (**16,482 trainable parameters**).  
*(Values in brackets `[default: ...]` indicate the class default `d_model=64`, which yields **36,482 trainable parameters**.)*

Example input batch: `B=2`, `L_raw=100,000` (`~32x` downsampling in `conv_stem` -> `L_2 = 3,125`).

```mermaid
flowchart TD
    IN(["Input Waveform x<br/>Shape: [B, 1, L_raw] (ex: [2, 1, 100000])"])

    subgraph STEM["conv_stem: 1D Conv Stem (32x Downsampling) — 7,840 params [default: 15,104]"]
        direction TB
        C0["Conv1d(1 -> 32, k=15, s=8, p=7)<br/>weight: (32, 1, 15) = 480<br/>bias: (32,) = 32<br/>Total: 512 params<br/>Out: [B, 32, L_1] (ex: [2, 32, 12500])"]
        BN0["BatchNorm1d(32)<br/>weight (gamma): (32,) = 32<br/>bias (beta): (32,) = 32<br/>buffers: running_mean (32,), running_var (32,),<br/>num_batches_tracked () [non-trainable]<br/>Total: 64 trainable params"]
        ACT0(["Activation: GELU<br/>0 params"])
        C1["Conv1d(32 -> 32, k=7, s=4, p=3) [default out: 64]<br/>weight: (32, 32, 7) = 7,168 [default: (64,32,7)=14,336]<br/>bias: (32,) = 32 [default: (64,)=64]<br/>Total: 7,200 params [default: 14,400]<br/>Out: [B, 32, L_2] (ex: [2, 32, 3125])"]
        BN1["BatchNorm1d(32) [default: 64]<br/>weight (gamma): (32,) = 32 [default: 64]<br/>bias (beta): (32,) = 32 [default: 64]<br/>buffers: running_mean (32,), running_var (32,),<br/>num_batches_tracked () [non-trainable]<br/>Total: 64 trainable params [default: 128]"]
        ACT1(["Activation: GELU<br/>0 params"])

        C0 --> BN0 --> ACT0 --> C1 --> BN1 --> ACT1
    end

    IN --> C0

    subgraph BLOCK0["ssm_layers[0]: SSMBlock (d_model=32, d_state=32) — 4,256 params [default: 10,560]"]
        direction TB
        B0_IN["Block 0 Input<br/>[B, 32, L_2]"]
        B0_LN["transpose(1,2) -> LayerNorm(32) -> transpose(1,2)<br/>weight: (32,) = 32 [default: 64]<br/>bias: (32,) = 32 [default: 64]<br/>Total: 64 params [default: 128]"]

        subgraph B0_SSM["S4DRealLayer(d_model=32, d_state=32) — 3,136 params [default: 6,272]"]
            direction TB
            B0_P["SSM Parameters:<br/>log_A: (32, 32) = 1,024 [default: (64,32)=2,048]<br/>B: (32, 32) = 1,024 [default: (64,32)=2,048]<br/>C: (32, 32) = 1,024 [default: (64,32)=2,048]<br/>D: (32,) = 32 [default: (64,)=64]<br/>log_dt: (32,) = 32 [default: (64,)=64]"]
            B0_K["Kernel: A = -exp(log_A), dt = exp(log_dt)<br/>K(t) = sum_n(C * B * dt * exp(A * dt * t))<br/>Shape: [32, L_2]"]
            B0_FFT["FFT Conv (n_fft = 2 * L_2):<br/>irfft(rfft(x_norm) * rfft(K))[..., :L_2]"]
            B0_D(("Skip + x_norm * D<br/>[B, 32, L_2]"))
            B0_P --> B0_K --> B0_FFT --> B0_D
        end

        B0_ACT(["Activation: GELU<br/>0 params"])
        B0_LIN["transpose(1,2) -> Linear(32 -> 32) -> transpose(1,2)<br/>weight: (32, 32) = 1,024 [default: (64,64)=4,096]<br/>bias: (32,) = 32 [default: (64,)=64]<br/>Total: 1,056 params [default: 4,160]"]
        B0_DROP["Dropout(p=0.1)<br/>0 params"]
        B0_ADD(("Residual Add<br/>residual + y<br/>Out: [B, 32, L_2]"))

        B0_IN --> B0_LN --> B0_FFT
        B0_IN -->|residual| B0_ADD
        B0_LN -->|x_norm| B0_D
        B0_D --> B0_ACT --> B0_LIN --> B0_DROP --> B0_ADD
    end

    ACT1 --> B0_IN

    subgraph BLOCK1["ssm_layers[1]: SSMBlock (d_model=32, d_state=32) — 4,256 params [default: 10,560]"]
        direction TB
        B1_IN["Block 1 Input<br/>[B, 32, L_2]"]
        B1_LN["transpose(1,2) -> LayerNorm(32) -> transpose(1,2)<br/>weight: (32,) = 32 [default: 64]<br/>bias: (32,) = 32 [default: 64]<br/>Total: 64 params [default: 128]"]

        subgraph B1_SSM["S4DRealLayer(d_model=32, d_state=32) — 3,136 params [default: 6,272]"]
            direction TB
            B1_P["SSM Parameters:<br/>log_A: (32, 32) = 1,024 [default: (64,32)=2,048]<br/>B: (32, 32) = 1,024 [default: (64,32)=2,048]<br/>C: (32, 32) = 1,024 [default: (64,32)=2,048]<br/>D: (32,) = 32 [default: (64,)=64]<br/>log_dt: (32,) = 32 [default: (64,)=64]"]
            B1_K["Kernel: A = -exp(log_A), dt = exp(log_dt)<br/>K(t) = sum_n(C * B * dt * exp(A * dt * t))<br/>Shape: [32, L_2]"]
            B1_FFT["FFT Conv (n_fft = 2 * L_2):<br/>irfft(rfft(x_norm) * rfft(K))[..., :L_2]"]
            B1_D(("Skip + x_norm * D<br/>[B, 32, L_2]"))
            B1_P --> B1_K --> B1_FFT --> B1_D
        end

        B1_ACT(["Activation: GELU<br/>0 params"])
        B1_LIN["transpose(1,2) -> Linear(32 -> 32) -> transpose(1,2)<br/>weight: (32, 32) = 1,024 [default: (64,64)=4,096]<br/>bias: (32,) = 32 [default: (64,)=64]<br/>Total: 1,056 params [default: 4,160]"]
        B1_DROP["Dropout(p=0.1)<br/>0 params"]
        B1_ADD(("Residual Add<br/>residual + y<br/>Out: [B, 32, L_2]"))

        B1_IN --> B1_LN --> B1_FFT
        B1_IN -->|residual| B1_ADD
        B1_LN -->|x_norm| B1_D
        B1_D --> B1_ACT --> B1_LIN --> B1_DROP --> B1_ADD
    end

    B0_ADD --> B1_IN

    subgraph HEAD["Pooling & Classification Head — 130 params [default: 258]"]
        direction TB
        POOL["Temporal Global Average Pooling<br/>x.mean(dim=-1)<br/>0 params | Out: [B, 32] [default: [B, 64]]"]
        HLN["LayerNorm(32) [default: 64]<br/>weight: (32,) = 32 [default: 64]<br/>bias: (32,) = 32 [default: 64]<br/>Total: 64 params [default: 128]"]
        CLF["Linear(32 -> 2) [default: 64 -> 2]<br/>weight: (2, 32) = 64 [default: (2,64)=128]<br/>bias: (2,) = 2<br/>Total: 66 params [default: 130]"]

        POOL --> HLN --> CLF
    end

    B1_ADD --> POOL

    OUT(["Output Logits<br/>Shape: [B, 2] (Normal=0, Abnormal=1)"])
    TOTAL["TOTAL TRAINABLE PARAMETERS:<br/>16,482 params (d_model=32, num_layers=2, d_state=32)<br/>[36,482 params with default d_model=64]<br/>+ 130 non-trainable BatchNorm running buffers"]

    CLF --> OUT --> TOTAL
```

## Parameter Breakdown Table

| Module / Tensor | Shape (`d_model=32`) | Params (`d_model=32`) | Shape (`d_model=64`) | Params (`d_model=64`) |
| --- | --- | ---: | --- | ---: |
| `conv_stem.0.weight` | `(32, 1, 15)` | 480 | `(32, 1, 15)` | 480 |
| `conv_stem.0.bias` | `(32,)` | 32 | `(32,)` | 32 |
| `conv_stem.1.weight` (BN1d) | `(32,)` | 32 | `(32,)` | 32 |
| `conv_stem.1.bias` (BN1d) | `(32,)` | 32 | `(32,)` | 32 |
| `conv_stem.3.weight` | `(32, 32, 7)` | 7,168 | `(64, 32, 7)` | 14,336 |
| `conv_stem.3.bias` | `(32,)` | 32 | `(64,)` | 64 |
| `conv_stem.4.weight` (BN1d) | `(32,)` | 32 | `(64,)` | 64 |
| `conv_stem.4.bias` (BN1d) | `(32,)` | 32 | `(64,)` | 64 |
| `ssm_layers[0..1].norm.weight` | `2 × (32,)` | 64 | `2 × (64,)` | 128 |
| `ssm_layers[0..1].norm.bias` | `2 × (32,)` | 64 | `2 × (64,)` | 128 |
| `ssm_layers[0..1].ssm.log_A` | `2 × (32, 32)` | 2,048 | `2 × (64, 32)` | 4,096 |
| `ssm_layers[0..1].ssm.B` | `2 × (32, 32)` | 2,048 | `2 × (64, 32)` | 4,096 |
| `ssm_layers[0..1].ssm.C` | `2 × (32, 32)` | 2,048 | `2 × (64, 32)` | 4,096 |
| `ssm_layers[0..1].ssm.D` | `2 × (32,)` | 64 | `2 × (64,)` | 128 |
| `ssm_layers[0..1].ssm.log_dt` | `2 × (32,)` | 64 | `2 × (64,)` | 128 |
| `ssm_layers[0..1].linear.weight` | `2 × (32, 32)` | 2,048 | `2 × (64, 64)` | 8,192 |
| `ssm_layers[0..1].linear.bias` | `2 × (32,)` | 64 | `2 × (64,)` | 128 |
| `norm.weight` | `(32,)` | 32 | `(64,)` | 64 |
| `norm.bias` | `(32,)` | 32 | `(64,)` | 64 |
| `classifier.weight` | `(2, 32)` | 64 | `(2, 64)` | 128 |
| `classifier.bias` | `(2,)` | 2 | `(2,)` | 2 |
| **Total Trainable Parameters** | | **16,482** | | **36,482** |
