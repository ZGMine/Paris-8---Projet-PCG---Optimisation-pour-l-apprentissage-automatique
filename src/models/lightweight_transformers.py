"""
Lightweight (Linformer-style) transformer for normal/abnormal heart sound classification, CinC 2016.

Pipeline: band-pass + resample + normalize -> random 5 s crops -> conv stem (tokenizer)
          -> small transformer (Linformer attention or full attention) -> attention pooling -> logit.

Set ATTENTION = "full" to get the standard-attention control with identical everything else.
No torchaudio needed.
"""
import time
from math import gcd
from pathlib import Path

import matplotlib.pyplot as plt 
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, sosfiltfilt, resample_poly
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader

from ..preprocess.PCGDataset import PCGDataset
from ..validation.plotting import plot_history, plot_confusion, weighted_bce   

# config
DATASET_PATH = "classification-of-heart-sound-recordings-the-physionetcomputing-in-cardiology-challenge-2016-1.0.0"
FS = 1000                   # sampling rate after resampling
WIN_S = 5                   # window length (s)
WIN = FS * WIN_S

ATTENTION = "linformer"     # "linformer" (low-rank) or "full" (standard attention, control)

# hyperparamètres
PROJ_K = 32 
D_MODEL = 48
N_HEADS = 4
N_LAYERS = 2
DROPOUT = 0.15

EPOCHS = 100
BATCH = 32
CROPS_PER_EPOCH = 4 
LR = 2e-3
SEED = 0

torch.manual_seed(SEED)
np.random.seed(SEED)


def pick_device():
    """Use the GPU only if a kernel actually runs on it (avoids 'no kernel image' crashes)."""
    if torch.cuda.is_available():
        try:
            (torch.zeros(1, device="cuda") + 1).item()
            return "cuda"
        except Exception as e:
            print("CUDA unusable with this PyTorch build, falling back to CPU:", str(e)[:80])
    return "cpu"


device = pick_device()


# preprocessing
def preprocess(x, fs_in):
    x = np.asarray(x, dtype=np.float64)
    sos = butter(4, [25, 400], btype="band", fs=fs_in, output="sos")
    x = sosfiltfilt(sos, x)
    g = gcd(FS, fs_in)
    x = resample_poly(x, FS // g, fs_in // g)
    x = (x - x.mean()) / (x.std() + 1e-8)
    if len(x) < WIN:
        x = np.pad(x, (0, WIN - len(x)), mode="wrap")
    return x.astype(np.float32)


def load_all(ds):
    """Preprocess every recording once. Labels and subset names come from ds.records."""
    recs = []
    for i, (path, _) in enumerate(ds.records):
        fs_in = sf.info(path).samplerate
        w, _ = ds[i]
        recs.append(preprocess(w.squeeze().numpy(), fs_in))
    labels = np.array([l for _, l in ds.records], dtype=np.int64)
    subsets = np.array([Path(p).parent.name for p, _ in ds.records])
    return recs, labels, subsets


def zscore(w):
    return (w - w.mean()) / (w.std() + 1e-8)


class CropDataset(Dataset):
    """Random 5 s window from a random recording (doubles as time-shift augmentation)."""
    def __init__(self, recs, labels, crops=CROPS_PER_EPOCH, augment=True):
        self.recs, self.labels, self.crops, self.augment = recs, labels, crops, augment

    def __len__(self):
        return len(self.recs) * self.crops

    def __getitem__(self, i):
        i = i % len(self.recs)
        x = self.recs[i]
        s = np.random.randint(0, len(x) - WIN + 1)
        w = x[s:s + WIN].copy()
        if self.augment:
            w += np.random.randn(WIN).astype(np.float32) * np.random.uniform(0, 0.1)
        w = zscore(w)
        return torch.from_numpy(w).unsqueeze(0), torch.tensor(self.labels[i], dtype=torch.float32)


# model
class ConvStem(nn.Module):
    """Waveform (B,1,5000) -> tokens (B,~157,D). Total stride 32."""
    def __init__(self, d_model):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, 15, stride=4, padding=7), nn.BatchNorm1d(16), nn.GELU(),
            nn.Conv1d(16, 32, 7, stride=4, padding=3), nn.BatchNorm1d(32), nn.GELU(),
            nn.Conv1d(32, d_model, 5, stride=2, padding=2), nn.BatchNorm1d(d_model), nn.GELU(),
        )

    def forward(self, x):
        return self.net(x).transpose(1, 2)


class Attention(nn.Module):
    """
    Multi-head self-attention, two flavours:
      proj_k=None : standard attention, cost O(N^2)
      proj_k=k    : Linformer. Keys and values are compressed along the SEQUENCE axis
                    from N tokens to k with a learned (N x k) matrix E, so the attention
                    map is N x k instead of N x N, cost O(N*k).
                    E is shared by keys, values and all heads (Linformer's sharing trick).
    Linformer needs a fixed sequence length N, which holds here (fixed windows).
    """
    def __init__(self, d_model, n_heads, seq_len, proj_k=None, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.dh = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.p = dropout
        self.E = None
        if proj_k is not None:
            self.E = nn.Parameter(torch.randn(seq_len, proj_k) / seq_len ** 0.5)

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = (t.view(B, N, self.h, self.dh).transpose(1, 2) for t in (q, k, v))
        if self.E is None:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.p if self.training else 0.0)
        else:
            k = torch.einsum("bhnd,nk->bhkd", k, self.E)
            v = torch.einsum("bhnd,nk->bhkd", v, self.E)
            a = torch.softmax(q @ k.transpose(-1, -2) / self.dh ** 0.5, dim=-1)
            a = F.dropout(a, self.p, self.training)
            y = a @ v
        return self.out(y.transpose(1, 2).reshape(B, N, D))


class Block(nn.Module):
    """Pre-norm transformer block: x + Attn(LN(x)), then x + MLP(LN(x))."""
    def __init__(self, d_model, n_heads, seq_len, proj_k, dropout):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = Attention(d_model, n_heads, seq_len, proj_k, dropout)
        self.ff = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(2 * d_model, d_model))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.drop(self.attn(self.n1(x)))
        return x + self.drop(self.ff(self.n2(x)))


class LightTransformer(nn.Module):
    def __init__(self, d_model=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS,
                 proj_k=PROJ_K, dropout=DROPOUT):
        super().__init__()
        self.tok = ConvStem(d_model)
        self.tok.eval()  
        with torch.no_grad():
            n_tokens = self.tok(torch.zeros(1, 1, WIN)).shape[1]
        self.tok.train()
        self.pos = nn.Parameter(torch.randn(1, n_tokens, d_model) * 0.02)
        self.blocks = nn.Sequential(*[Block(d_model, n_heads, n_tokens, proj_k, dropout)
                                      for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.att = nn.Linear(d_model, 1)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, 1)
        self.n_tokens = n_tokens

    def forward(self, x):
        t = self.blocks(self.tok(x) + self.pos)
        t = self.norm(t)
        w = torch.softmax(self.att(t), dim=1)
        return self.head(self.drop((w * t).sum(1))).squeeze(-1)


# evaluation
@torch.no_grad()
def predict(model, recs, stride=WIN // 2):
    """One probability per recording = mean over overlapping windows."""
    model.eval()
    probs = []
    for x in recs:
        starts = range(0, len(x) - WIN + 1, stride)
        w = np.stack([zscore(x[s:s + WIN]) for s in starts])
        w = torch.from_numpy(w).unsqueeze(1).to(device)
        probs.append(torch.sigmoid(model(w)).mean().item())
    return np.array(probs)


# métriques
def metrics(y, p, th=0.5):
    pred = p >= th
    se = (pred & (y == 1)).sum() / max((y == 1).sum(), 1) # recall / sensibilité (taux de vrais positifs)
    sp = (~pred & (y == 0)).sum() / max((y == 0).sum(), 1) # spécificité (taux de vrais négatifs)
    return se, sp, (se + sp) / 2


def main():
    # chargement des données
    ds = PCGDataset(DATASET_PATH)
    recs, labels, subsets = load_all(ds)
    print(f"{len(recs)} recordings | abnormal fraction {labels.mean():.2f} | device {device}")

    idx = np.arange(len(recs))

    # séparation des données
    tr, te = train_test_split(idx, test_size=0.15, stratify=labels, random_state=SEED)
    tr, va = train_test_split(tr, test_size=0.15 / 0.85, stratify=labels[tr], random_state=SEED)
   
    sub = lambda ids: ([recs[i] for i in ids], labels[ids])
    (r_tr, y_tr), (r_va, y_va), (r_te, y_te) = sub(tr), sub(va), sub(te)
    print(f"train {len(tr)} | val {len(va)} | test {len(te)}")

    loader = DataLoader(CropDataset(r_tr, y_tr), batch_size=BATCH, shuffle=True, drop_last=True)

    model = LightTransformer(proj_k=PROJ_K if ATTENTION == "linformer" else None).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{ATTENTION} attention | tokens {model.n_tokens} | parameters {n_params:,}")

    pos_weight = torch.tensor((y_tr == 0).sum() / max((y_tr == 1).sum(), 1),
                              dtype=torch.float32, device=device)

    # fonction de perte
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # optimiseur
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR, total_steps=EPOCHS * len(loader), pct_start=0.15)

    # historique pour les courbes d'évolution
    history = {"train_loss": [], "val_loss": [], "se": [], "sp": [], "score": []}

    # meilleurs poids
    best, best_state = -1, None

    # boucle d'entraînement
    for ep in range(EPOCHS):
        model.train()
        total = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()
        p_va = predict(model, r_va)
        se, sp, score = metrics(y_va, p_va)
        history["train_loss"].append(total / len(loader))
        history["val_loss"].append(weighted_bce(y_va, p_va, float(pos_weight)))
        history["se"].append(se); history["sp"].append(sp); history["score"].append(score)
        print(f"ep {ep+1:02d} loss {total/len(loader):.4f} | val Se {se:.3f} Sp {sp:.3f} score {score:.3f}")
        if score > best:
            best, best_state = score, {k: v.clone() for k, v in model.state_dict().items()}

    # chargement du modèle avec les meilleurs poids
    model.load_state_dict(best_state)

    # sauvegarde du meilleur modèle
    torch.save(best_state, f"best_{ATTENTION}.pt")

    t0 = time.time()
    p_te = predict(model, r_te)
    dt = (time.time() - t0) / len(r_te)
    se, sp, score = metrics(y_te, p_te)
    print(f"\nTEST  Se {se:.3f}  Sp {sp:.3f}  mean {score:.3f} | {n_params:,} params | {dt*1000:.0f} ms/recording")

    # courbes d'évolution et matrice de confusion
    plot_history(history)
    plot_confusion(y_te, p_te)
    plt.show()


if __name__ == "__main__":
    main()