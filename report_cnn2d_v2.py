"""
Figures et tableau de résultats du CNN 2D version 2, à partir de outputs/cnn2d_v2/results.json.

Lancement (après train_cnn2d_v2.py) :
    python report_cnn2d_v2.py
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.flop_counter import FlopCounterMode

from src.models.cnn2d_v2 import ResCNN2D
from src.preprocess.features import FeatureConfig, build_cache
from train_cnn2d_v2 import EVAL_HOP_S, WINDOW_S, metrics, sliding_windows

# Palette : bleu / orange / vert d'eau (ordre fixe), encres et grille discrètes
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold", "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white", "axes.axisbelow": True,
})


def training_curves(runs, path, unit="seeds"):
    """Perte (entraînement / validation) et Se / Sp / MAcc de validation, moyenne des seeds."""
    epochs = [h["epoch"] for h in runs[0]["history"]]
    def mean(key):
        return np.mean([[h[key] for h in r["history"]] for r in runs], axis=0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for r in runs:
        ax1.plot(epochs, [h["train_loss"] for h in r["history"]], color=BLUE, lw=0.8, alpha=0.25)
        ax1.plot(epochs, [h["val_loss"] for h in r["history"]], color=ORANGE, lw=0.8, alpha=0.25)
    ax1.plot(epochs, mean("train_loss"), color=BLUE, lw=2, label="Entraînement (pondérée)")
    ax1.plot(epochs, mean("val_loss"), color=ORANGE, lw=2, label="Validation (log-loss)")
    ax1.set(title="Perte par époque", xlabel="Époque", ylabel="Perte")
    ax1.legend(loc="upper right")

    for key, color, name in [("val_se", AQUA, "Se"), ("val_sp", ORANGE, "Sp"), ("val_macc", BLUE, "MAcc")]:
        ax2.plot(epochs, mean(key), color=color, lw=2.2 if key == "val_macc" else 1.3, label=name)
    best = [r["best_epoch"] for r in runs]
    ax2.scatter(best, [r["history"][b - 1]["val_macc"] for r, b in zip(runs, best)], s=36,
                color=BLUE, edgecolor="white", linewidth=1.5, zorder=3, label="Modèle retenu")
    ax2.axhline(0.9, color=INK2, lw=1, ls="--")
    ax2.text(epochs[len(epochs) // 3], 0.902, "objectif 0,90", color=INK2, fontsize=8, va="bottom")
    ax2.set(title=f"Validation (moyenne de {len(runs)} {unit})" if len(runs) > 1 else "Validation",
            xlabel="Époque", ylabel="Score", ylim=(0.6, 1.0), xlim=(epochs[0], epochs[-1]))
    ax2.legend(loc="lower right", ncol=2)
    fig.savefig(path); plt.close(fig)


def confusion_matrix_plot(m, path, title):
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    rates = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.4, 3.9))
    ax.imshow(rates, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#2370cd", "#0e3d7e"]),
              vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n{rates[i, j]:.1%}", ha="center", va="center", fontsize=12,
                    color="white" if rates[i, j] > 0.5 else INK, fontweight="bold")
    ax.set_xticks([0, 1], ["Normal", "Anormal"]); ax.set_yticks([0, 1], ["Normal", "Anormal"])
    ax.set(xlabel="Prédiction", ylabel="Vérité", title=title)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(path); plt.close(fig)


def roc_plot(y, p_ens, p_runs, path):
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for p in p_runs:
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=BLUE, lw=0.8, alpha=0.3)
    fpr, tpr, _ = roc_curve(y, p_ens)
    auc = roc_auc_score(y, p_ens)
    ax.plot(fpr, tpr, color=BLUE, lw=2, label=f"Ensemble (AUC = {auc:.3f})")
    m = metrics(y, p_ens)
    ax.scatter([1 - m["sp"]], [m["se"]], s=48, color=ORANGE, edgecolor="white", linewidth=1.5, zorder=3,
               label=f"Seuil 0,5 : Se {m['se']:.3f}, Sp {m['sp']:.3f}")
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls="--")
    ax.set(xlabel="1 − Spécificité", ylabel="Sensibilité", title="Courbe ROC (test)", xlim=(0, 1), ylim=(0, 1.01))
    ax.legend(loc="lower right", fontsize=9)
    fig.savefig(path); plt.close(fig)
    return auc


def per_subset_plot(y, p, subsets, path):
    names = sorted(set(subsets))
    acc, counts = [], []
    for s in names:
        mask = subsets == s
        acc.append(((p[mask] > 0.5).astype(int) == y[mask]).mean())
        counts.append(int(mask.sum()))
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    bars = ax.bar([f"training-{s}" for s in names], acc, color=BLUE, width=0.6, edgecolor="white", linewidth=2)
    for b, a, n in zip(bars, acc, counts):
        ax.text(b.get_x() + b.get_width() / 2, a + 0.01, f"{a:.1%}\nn={n}", ha="center", va="bottom",
                fontsize=8.5, color=INK)
    ax.set(ylim=(0, 1.15), ylabel="Accuracy", title="Accuracy sur le test, par sous-base")
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    fig.savefig(path); plt.close(fig)
    return {str(k): v for k, v in zip(names, zip(acc, counts))}


def progression_plot(rows, path):
    """MAcc test : de la version 1 à la version 2 (même partition)."""
    labels = [r[0] for r in rows]; values = [r[1] for r in rows]; errs = [r[2] for r in rows]
    fig, ax = plt.subplots(figsize=(7.6, 0.55 * len(rows) + 1.2))
    y = np.arange(len(rows))[::-1]
    colors = [AXIS] + [BLUE] * (len(rows) - 1)
    ax.barh(y, values, color=colors, height=0.55, edgecolor="white", linewidth=2)
    for yi, v, e in zip(y, values, errs):
        if e:
            ax.errorbar(v, yi, xerr=e, color=INK2, capsize=3, lw=1)
    for yi, v, e in zip(y, values, errs):
        ax.text(v + (e or 0) + 0.004, yi, f"{v:.3f}" + (f" ± {e:.3f}" if e else ""), va="center", fontsize=9, color=INK)
    ax.axvline(0.9, color=INK2, lw=1, ls="--")
    ax.text(0.9, y[0] + 0.45, " objectif 0,90", color=INK2, fontsize=8, va="top")
    ax.set_yticks(y, labels)
    ax.set(xlim=(0.8, 0.97), xlabel="MAcc sur le test (486 enregistrements)",
           title="Progression du CNN 2D (même partition 70 / 15 / 15)")
    ax.grid(axis="y", visible=False)
    fig.savefig(path); plt.close(fig)


@torch.no_grad()
def macs_per_window(model, in_channels, n_mels, window):
    """Multiplications-accumulations pour UNE fenêtre de 5 s (FLOPs / 2), hors calcul du Log-Mel."""
    model.eval()
    with FlopCounterMode(display=False) as counter:
        model(torch.zeros(1, in_channels, n_mels, window))
    return counter.get_total_flops() / 2


@torch.no_grad()
def latency(models, specs, indices, window, hop):
    for m in models:
        m.eval()
    start = time.perf_counter()
    for i in indices:
        w = sliding_windows(specs[i], window, hop)
        np.mean([torch.softmax(m(w), dim=1)[:, 1].mean().item() for m in models])
    return (time.perf_counter() - start) / len(indices) * 1000


def run_name(r):
    return r.get("name", f"seed{r['seed']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="outputs/cnn2d_v2")
    parser.add_argument("--ablations", default="outputs/cnn2d_v2/ablations",
                        help="résultats des variantes (partition fixe) pour la figure de progression")
    args = parser.parse_args()
    out = Path(args.out)
    res = json.load(open(out / "results.json"))
    cfg_args = res["config"]
    cv = bool(cfg_args.get("cv"))
    unit = "plis" if cv else "seeds"
    cfg = FeatureConfig(**res["config"]["features"])
    cache = build_cache(cfg)
    labels, subsets, specs = cache["labels"], cache["subsets"], cache["specs"]
    test_idx = np.array(res["split"]["test"])
    y = labels[test_idx]
    runs, ens = res["runs"], res["ensemble"]
    p_ens = np.array(ens["p_test"])

    training_curves(runs, out / "training_curves.png", unit)
    confusion_matrix_plot(ens["test"], out / "confusion_matrix.png",
                          f"Test : ensemble de {len(runs)} modèles")
    if cv:
        confusion_matrix_plot(ens["oof"], out / "confusion_matrix_cv.png",
                              f"Validation croisée {len(runs)} plis (hors-pli)")
    auc = roc_plot(y, p_ens, [r["p_test"] for r in runs], out / "roc_curve.png")
    subset_acc = per_subset_plot(y, p_ens, subsets[test_idx], out / "per_subset.png")

    single = [r["test"]["macc"] for r in runs]
    rows = [("V1 : CNN 2D léger (1 282 param.)", 0.873, None)]
    abl = Path(args.ablations)
    if (abl / "sans_ema_seed0.json").exists():
        a = json.load(open(abl / "sans_ema_seed0.json"))
        rows.append(("V2 sans EMA (1 modèle)", a["runs"][0]["test"]["macc"], None))
    if (abl / "partition_fixe_4seeds.json").exists():
        a = json.load(open(abl / "partition_fixe_4seeds.json"))
        m = [r["test"]["macc"] for r in a["runs"]]
        rows.append((f"V2 + EMA (1 modèle, moy. {len(m)} seeds)", float(np.mean(m)), float(np.std(m))))
        rows.append((f"V2 + EMA, ensemble de {len(m)} seeds", a["ensemble"]["test"]["macc"], None))
    rows.append((f"V2 : 1 modèle par pli (moy. {len(runs)})" if cv else f"V2 : 1 modèle (moy. {len(runs)})",
                 float(np.mean(single)), float(np.std(single))))
    rows.append((f"V2 finale : ensemble de {len(runs)} {unit}", ens["test"]["macc"], None))
    progression_plot(rows, out / "progression.png")

    window = round(WINDOW_S * cfg.frames_per_second); hop = round(EVAL_HOP_S * cfg.frames_per_second)
    models = []
    for r in runs:
        m = ResCNN2D(in_channels=specs[0].shape[0], widths=tuple(cfg_args["widths"]), dropout=cfg_args["dropout"])
        m.load_state_dict(torch.load(out / "checkpoints" / f"rescnn2d_{run_name(r)}.pt"))
        models.append(m)
    torch.set_num_threads(1)
    lat_single = latency(models[:1], specs, test_idx, window, hop)
    lat_ens = latency(models, specs, test_idx, window, hop)
    macs = macs_per_window(models[0], specs[0].shape[0], specs[0].shape[1], window)

    summary = {
        "n_parameters_per_model": res["n_parameters"], "n_models": len(runs), "mode": "cv" if cv else "fixed",
        "single_test_macc_mean": float(np.mean(single)), "single_test_macc_std": float(np.std(single)),
        "single_test_acc_mean": float(np.mean([r["test"]["acc"] for r in runs])),
        "ensemble_test": ens["test"], "ensemble_oof": ens.get("oof"), "ensemble_val": ens.get("val"),
        "test_auc": float(auc),
        "macs_per_window_single": macs, "macs_per_window_ensemble": macs * len(models),
        "latency_ms_single_1thread": lat_single, "latency_ms_ensemble_1thread": lat_ens,
        "per_subset_test_acc": {k: {"acc": float(a), "n": n} for k, (a, n) in subset_acc.items()},
        "per_model": [{"name": run_name(r), "best_epoch": r["best_epoch"], "val_macc": r["val"]["macc"],
                       **{f"test_{k}": r["test"][k] for k in ["se", "sp", "macc", "acc"]}} for r in runs],
    }
    json.dump(summary, open(out / "summary.json", "w"), indent=1)

    e = ens["test"]
    print("| Modèle | Époque retenue | MAcc val. | Se | Sp | MAcc test | Accuracy test |\n|---|---|---|---|---|---|---|")
    for r in runs:
        t = r["test"]
        print(f"| {run_name(r)} | {r['best_epoch']} | {r['val']['macc']:.3f} | {t['se']:.3f} | {t['sp']:.3f} | "
              f"{t['macc']:.3f} | {t['acc']:.1%} |")
    print(f"| **Ensemble** | | | {e['se']:.3f} | {e['sp']:.3f} | **{e['macc']:.3f}** | **{e['acc']:.1%}** |")
    if cv:
        o = ens["oof"]
        print(f"CV hors-pli : Se {o['se']:.3f} Sp {o['sp']:.3f} MAcc {o['macc']:.4f} Acc {o['acc']:.4f} "
              f"(TP {o['tp']} TN {o['tn']} FP {o['fp']} FN {o['fn']})")
    print(f"Test : TP {e['tp']} TN {e['tn']} FP {e['fp']} FN {e['fn']}")
    print(f"AUC test {auc:.3f} | latence 1 modèle {lat_single:.2f} ms | ensemble {lat_ens:.2f} ms (CPU, 1 thread)")
    print(f"MACs par fenêtre de 5 s : {macs / 1e6:.2f} M (1 modèle), {macs * len(models) / 1e6:.2f} M (ensemble)")
    print("Par sous-base :", {k: f"{a:.3f} (n={n})" for k, (a, n) in subset_acc.items()})
    print("Progression :", [(r[0], round(r[1], 4)) for r in rows])


if __name__ == "__main__":
    main()
