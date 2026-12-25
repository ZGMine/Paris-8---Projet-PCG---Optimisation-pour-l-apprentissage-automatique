# Enhancing Hybrid CNN Architectures with a State Space Model for Phonocardiogram Classification

Academic research project completed for the Master M2 I2A module **Optimisation et techniques avancées pour l'apprentissage automatique** at **Université Paris 8** (Oualid, Julien, Aurélien).

We revisit the **PhysioNet/CinC Challenge 2016** heart sound (phonocardiogram, PCG) benchmark ten years on under strict parameter frugality. After exploring three architectural paradigms in parallel—compact 2D-CNNs, full/linear-complexity Transformers, and diagonal State Space Models (SSMs)—we propose a **Micro Gated Multimodal Hybrid** that pairs a **674-parameter 1D diagonal SSM** with **1,012-parameter 2D spectral CNNs** (`MFCC`, `LOG-MEL`, `MEL`) through an input-conditioned **Gated MLP router** (`274–552` parameters).

- **Full IEEE Report (PDF):** [`docs/Enhancing Hybrid CNN Architectures with a State Space Model for Phonocardiogram Classification.pdf`](docs/Enhancing%20Hybrid%20CNN%20Architectures%20with%20a%20State%20Space%20Model%20for%20Phonocardiogram%20Classification.pdf)
- **LaTeX Source:** [`docs/Enhancing Hybrid CNN Architectures with a State Space Model for Phonocardiogram Classification.tex`](docs/Enhancing%20Hybrid%20CNN%20Architectures%20with%20a%20State%20Space%20Model%20for%20Phonocardiogram%20Classification.tex)
- **Main Experiment Notebook:** [`Enhancing Hybrid CNN Architectures with State Space Model for Phonocardiogram Classification.ipynb`](Enhancing%20Hybrid%20CNN%20Architectures%20with%20State%20Space%20Model%20for%20Phonocardiogram%20Classification.ipynb)

---

## Key Highlights

- **Ultra-Lightweight Winner (`SSM_MFCC`):** At just **1,960 trainable parameters** (`<2 KB` in `int8`) and **0.643 ms/recording** inference latency, `SSM_MFCC` achieves **88.27 ± 0.63% Held-Out Test MAcc** (`89.20%` Sensitivity, `87.34%` Specificity, `87.72%` Accuracy, `-1.94 pp` Dev→Test gap) across 5 fixed seeds on a per-subset class-stratified, recording-disjoint `75/10/15` split (`2,429 / 324 / 487`) — surpassing the 2016 Challenge 1st-place score (`86.02%` MAcc), every 2D-CNN-only baseline, and the 3-CNN ensemble (`MFCC_LOG-MEL_MEL`, `3,473` params, `86.30%` MAcc) with 44% fewer parameters.
- **Consistent SSM Gains:** The **Top-4 combinations out of all 15** include the 674-parameter `SSM` branch. Individual seeds reach up to **90.14% Test MAcc** (`91.99%` Acc) on `SSM_MFCC_LOG-MEL`.
- **Zero Branch Collapse (LOMO Audit):** Deleting `SSM` from `SSM_MFCC` drops Test Accuracy by **−5.05 pp** and MAcc by **−3.99 pp**; deleting `MFCC` drops Accuracy by **−4.27 pp** and MAcc by **−10.18 pp**. Without hospital metadata, the 6-unit Gated MLP router shifts trust dynamically by acoustic domain (assigning `0.593` and `0.588` weight to `SSM` on gain-shifted `training-b` and `training-d`, versus balanced `~0.50` on `training-a` and `training-c`).
- **Parameter Efficiency vs. Literature:** `27×` smaller than wearable LEPCNet (`52.67k` params), `25×–34×` smaller than our team's Transformer/Linformer track (`49.9k–67.5k` params), and `1,300×` smaller than AudioFuse (`2.56M` params).

---

## Deterministic 15-Combination × 5-Seed Leaderboard

Evaluated on the recording-disjoint, per-subset class-stratified **`75_10_15_split`** (`2,429` Train / `324` Dev / `487` Held-Out Test) across 5 fixed seeds (`42, 142, 242, 342, 442`), `500` max epochs (`patience=25`), class-weighted cross-entropy ($\alpha = 0.75$, label smoothing $\varepsilon = 0.03$), selecting each checkpoint strictly by best **Dev MAcc**.

| Rank | Combination | Params | Latency (ms/rec) | Dev MAcc (%) | Test MAcc (%) | Test Acc (%) | Se (%) | Sp (%) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`SSM_MFCC`** | **1,960** | **0.643** | 90.21 ± 0.61 | **88.27 ± 0.63** | 87.72 ± 1.36 | **89.20** | 87.34 |
| **2** | **`SSM_MFCC_LOG-MEL`** | 3,111 | 0.854 | 90.91 ± 0.69 | **87.58 ± 1.49** | 89.69 ± 1.20 | 84.00 | 91.16 |
| **3** | **`SSM_MFCC_MEL`** | 3,111 | 0.839 | 91.13 ± 0.79 | **87.40 ± 1.88** | 88.58 ± 1.55 | 85.40 | 89.40 |
| **4** | **`Full_Combination`** | 4,262 | 1.050 | 92.10 ± 1.24 | **87.01 ± 1.73** | **89.73 ± 0.80** | 82.40 | **91.63** |
| 5 | `MFCC_LOG-MEL` | 2,322 | 0.417 | 90.40 ± 0.58 | 86.53 ± 1.28 | 87.31 ± 1.46 | 85.20 | 87.85 |
| 6 | `SSM_MEL` | 1,960 | 0.620 | 91.25 ± 0.26 | 86.44 ± 1.20 | 86.82 ± 1.41 | 85.80 | 87.08 |
| 7 | `MFCC_LOG-MEL_MEL` | 3,473 | 0.613 | 90.51 ± 1.18 | 86.30 ± 1.12 | 85.17 ± 2.46 | 88.20 | 84.39 |
| 8 | `MFCC_MEL` | 2,322 | 0.404 | 90.36 ± 0.83 | 86.24 ± 0.87 | 86.73 ± 1.31 | 85.40 | 87.08 |
| 9 | `SSM_LOG-MEL_MEL` | 3,111 | 0.827 | 89.83 ± 0.30 | 86.15 ± 1.61 | 88.13 ± 1.12 | 82.80 | 89.51 |
| 10 | `MEL` | 1,012 | 0.188 | 88.47 ± 0.33 | 85.61 ± 1.40 | 83.49 ± 1.80 | 89.20 | 82.02 |
| 11 | `MFCC` | 1,012 | 0.204 | 90.51 ± 1.49 | 85.46 ± 1.48 | 84.44 ± 2.89 | 87.20 | 83.72 |
| 12 | `SSM_LOG-MEL` | 1,960 | 0.633 | 90.67 ± 1.20 | 85.00 ± 1.08 | 87.35 ± 1.01 | 81.00 | 88.99 |
| 13 | `LOG-MEL_MEL` | 2,322 | 0.396 | 89.86 ± 0.56 | 84.88 ± 2.30 | 86.57 ± 2.93 | 82.00 | 87.75 |
| 14 | `LOG-MEL` | 1,012 | 0.199 | 89.51 ± 1.47 | 84.87 ± 1.58 | 86.33 ± 2.97 | 82.40 | 87.34 |
| 15 | `SSM` | 674 | 0.412 | 88.05 ± 0.91 | 83.83 ± 1.23 | 84.31 ± 1.48 | 83.00 | 84.65 |

![5-Seed Held-Out Test Metrics Across All 15 Combinations](images/combos_metrics.png)

![Parameter and Latency Pareto Frontier](images/efficiency_frontier.png)

---

## Architecture Overview

To keep architectural comparisons clean and reproducible, `PCGDataset` (`src/preprocess/PCGDataset.py`) serves **raw variable-length 2,000 Hz waveforms untouched** (`transform=None`). Every branch computes its own normalization, frontend, and valid-length padding mask internally during `forward()`:

1. **1D Diagonal SSM Branch (`SimpleSSMClassifier`, 674 params):**
   - Zero-parameter `PhysiologicalBandEnvelope1D` frontend: per-recording valid-sample standardization (removing up to `64×` cross-hospital gain variance), 8 log-energy Mel sub-bands covering `20–800 Hz`, and 4 short-time waveform envelope statistics at `62.5 Hz` ($L/32$ frames).
   - 1D stem projection (`12 → 8`) + single real diagonal `MinimalRealSSM` (`d_model=8`, `d_state=8`, exact $O(L \log L)$ FFT convolution) + masked temporal mean/max pooling.
2. **2D Spectral CNN Branches (`Simple2DCNNClassifier`, 1,012 params each):**
   - On-the-fly `MFCC`, `LOG-MEL`, or `MEL` extraction with first- and second-order deltas ($\Delta, \Delta^2$).
   - 3-stage depthwise-separable Conv2d backbone `(4, 6, 10)` + frequency average + masked temporal mean/max pooling.
3. **Input-Conditioned Gated MLP Fusion (`MultiBranchGatedHybridClassifier`):**
   - For unimodal baselines ($K=1$), the router is bypassed completely (`0` router parameters).
   - For multimodal hybrids ($K \ge 2$), a compact 6-unit Gated MLP reads concatenated branch embeddings and logits to emit per-sample softmax trust weights $g(x) \in \Delta^{K-1}$ plus a residual refinement logit, trained with per-sample modality dropout ($p_{\text{mod}} = 0.15$) to prevent branch collapse.

---

## Repository Structure

```text
.
├── Enhancing Hybrid CNN Architectures with State Space Model for Phonocardiogram Classification.ipynb
├── run_from_cli.sh                     # Headless notebook execution script
├── requirements.txt                    # Python dependencies (in addition to PyTorch & TorchAudio)
├── docs/
│   ├── Enhancing Hybrid CNN Architectures with a State Space Model for Phonocardiogram Classification.pdf
│   └── Enhancing Hybrid CNN Architectures with a State Space Model for Phonocardiogram Classification.tex
├── src/
│   ├── models/
│   │   ├── SimpleSSMClassifier.py      # PhysiologicalBandEnvelope1D, MinimalRealSSM, SimpleSSM, Bagging & Stacking
│   │   ├── Simple2DCNNClassifier.py    # Internal MFCC/LOG-MEL/MEL + deltas frontend & micro 2D-CNN
│   │   ├── MultiBranchHybridClassifier.py  # 15 COMBO_BRANCHES & MultiBranchGatedHybridClassifier
│   │   └── SimpleHybridClassifier.py   # Legacy 2-branch hybrid prototype
│   ├── preprocess/
│   │   ├── PCGDataset.py               # Raw variable-length waveform dataset (transform=None)
│   │   └── representation.py           # Exploratory audio transform utilities
│   └── training/
│       ├── train.py                    # Padding collate_fn, BinaryMAccMetric, class-weighted CE, Ignite loop
│       └── experiments.py              # Class-stratified splitting, multi-split eval, 15x5 deterministic benchmark
├── checkpoints/
│   ├── subset_models/                  # 6 per-subset SimpleSSM baselines (training-a .. training-f)
│   ├── group_models/                   # 5 multi-subset specialist SimpleSSM models
│   ├── stacked_11_{linear,gated}.pt    # 11-expert linear and gated stacking combiners
│   ├── multibranch_splits/             # 8 split-protocol checkpoints for SSM_MFCC + split_results.{json,csv}
│   └── multibranch_hybrid/             # All 15x5 seed checkpoints, best_combo_*.pt, best_multibranch_final.pt & JSON/CSV
└── images/                             # All 10 publication figures referenced by the IEEE paper
```

> **Team Exploration Branches:** Alongside this main SSM–CNN hybrid branch (`Aurelien_SSM`), the parallel paradigm explorations reported in the paper live on `oualid-cnn2d` (Track 1: 2D-CNNs) and `Julien_Transformers` (Track 2: Full Attention & Linformer with window-length and positional-encoding ablations).

---

## Dataset & Reproduction

### 1. Download PhysioNet/CinC Challenge 2016
Download `training-a` through `training-f` from [PhysioNet Challenge 2016 (v1.0.0)](https://physionet.org/content/challenge-2016/1.0.0/#files) and place them under:
```text
classification-of-heart-sound-recordings-the-physionetcomputing-in-cardiology-challenge-2016-1.0.0/
├── training-a/
├── training-b/
├── training-c/
├── training-d/
├── training-e/
└── training-f/
```

### 2. Install Dependencies
Install PyTorch and TorchAudio matching your CUDA/CPU platform, then install the remaining packages:
```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchaudio
pip install -r requirements.txt
```

### 3. Run the Full Experimental Pipeline (6 hours on GPU)
Run interactively in Jupyter, or execute end-to-end headlessly:
```bash
./run_from_cli.sh
```

### 4. Quick Inference with the Winning Checkpoint (`SSM_MFCC`)
```python
import torch
from src.models.MultiBranchHybridClassifier import MultiBranchGatedHybridClassifier

model, ckpt = MultiBranchGatedHybridClassifier.from_checkpoint(
    "checkpoints/multibranch_hybrid/best_multibranch_final.pt",
    device="cpu",
)

# Batch of raw 2,000 Hz waveforms: shape [B, 1, L]
waveform = torch.randn(1, 1, 2000 * 10)
with torch.no_grad():
    out = model.forward_with_details(waveform)
    probs = torch.softmax(out["logits"], dim=-1)  # [normal, abnormal]
    gates = out["gates"]                          # [SSM weight, MFCC weight]
print("Probabilities [normal, abnormal]:", probs.tolist())
print("Router trust [SSM, MFCC]:", gates.tolist())
```
