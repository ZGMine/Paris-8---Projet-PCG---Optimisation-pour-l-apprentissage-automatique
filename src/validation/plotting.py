import numpy as np
import matplotlib.pyplot as plt


def weighted_bce(y, p, pos_weight, eps=1e-7):
    p = np.clip(p, eps, 1 - eps)
    return float(np.mean(-(pos_weight * y * np.log(p) + (1 - y) * np.log(1 - p))))


def plot_history(history, save_path="training_curves.png"):
    """
    history: dict of equal-length lists with keys
             train_loss, val_loss, se, sp, score  (one value per epoch)
    Left: loss curves. Right: sensitivity / specificity / mean score. Dashed line = best epoch.
    """
    epochs = np.arange(1, len(history["score"]) + 1)
    best = int(np.argmax(history["score"])) + 1

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))

    ax1.plot(epochs, history["train_loss"], label="train (window-level, dropout + noise)")
    ax1.plot(epochs, history["val_loss"], label="validation (recording-level)")
    ax1.axvline(best, color="gray", ls="--", lw=1)
    ax1.set_title("Weighted BCE loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, history["se"], label="sensitivity", alpha=0.8)
    ax2.plot(epochs, history["sp"], label="specificity", alpha=0.8)
    ax2.plot(epochs, history["score"], label="mean (Se+Sp)/2", color="black", lw=2)
    ax2.axvline(best, color="gray", ls="--", lw=1, label=f"best epoch ({best})")
    ax2.set_title("Validation metrics")
    ax2.set_xlabel("epoch")
    ax2.set_ylim(0.5, 1.0)
    ax2.grid(alpha=0.3)
    ax2.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    return fig


def plot_confusion(y_true, probs, th=0.5, class_names=("Normal", "Abnormal"),
                   save_path="confusion_matrix.png"):
    """Confusion matrix with counts and row-normalised percentages (row % = recall of that class)."""
    y_true = np.asarray(y_true).astype(int)
    pred = (np.asarray(probs) >= th).astype(int)
    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(y_true, pred):
        cm[t, p] += 1
    pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n{pct[i, j]*100:.1f}%", ha="center", va="center",
                    color="white" if pct[i, j] > 0.5 else "black", fontsize=12)
    ax.set_xticks([0, 1], class_names)
    ax.set_yticks([0, 1], class_names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    se, sp = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    ax.set_title(f"Test  Se {se:.3f} | Sp {sp:.3f} | threshold {th}")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    return fig