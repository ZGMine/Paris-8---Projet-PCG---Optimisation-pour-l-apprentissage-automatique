"""
Entraînement du CNN 2D version 2 (ResCNN2D) sur PhysioNet/CinC 2016.

Lancement depuis la racine du dépôt :
    python train_cnn2d_v2.py                     # 1 modèle, seed 0
    python train_cnn2d_v2.py --seeds 0 1 2 3     # 4 modèles (ensemble), même partition
    python train_cnn2d_v2.py --cv 5              # version finale : ensemble de 5 plis

Même partition que la version 1 : 70 / 15 / 15 stratifiée, random_state=0.
Résultats écrits dans outputs/cnn2d_v2/.
"""

import argparse
import copy
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import Dataset, DataLoader

from src.models.cnn2d_v2 import ResCNN2D, count_parameters
from src.preprocess.features import FeatureConfig, build_cache


OUT_DIR = Path("outputs/cnn2d_v2")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WINDOW_S = 5.0            # fenêtre de 5 s, comme la version 1 et les autres modèles du groupe
EVAL_HOP_S = 2.5          # évaluation : une fenêtre toutes les 2,5 s


def split_indices(labels, seed=0):
    """Partition 70 / 15 / 15 stratifiée, identique à train_cnn2d.py (version 1)."""
    idx = np.arange(len(labels))
    train, test = train_test_split(idx, test_size=0.15, stratify=labels, random_state=seed)
    train, val = train_test_split(train, test_size=0.15 / 0.85, stratify=labels[train], random_state=seed)
    return np.sort(train), np.sort(val), np.sort(test)


class RandomCropDataset(Dataset):
    """À chaque passage : une fenêtre de 5 s au hasard, et SpecAugment léger."""

    def __init__(self, specs, labels, indices, window, crops_per_record=4, spec_augment=True):
        self.specs, self.labels, self.indices = specs, labels, indices
        self.window, self.crops, self.spec_augment = window, crops_per_record, spec_augment

    def __len__(self):
        return len(self.indices) * self.crops

    def __getitem__(self, k):
        i = self.indices[k % len(self.indices)]
        spec = self.specs[i]
        start = np.random.randint(0, spec.shape[-1] - self.window + 1)
        x = spec[..., start:start + self.window].clone()
        if self.spec_augment:
            # un masque de fréquence (<= 4 bandes) et deux masques de temps (<= 0,5 s)
            f = np.random.randint(0, 5)
            f0 = np.random.randint(0, x.shape[1] - f + 1)
            x[:, f0:f0 + f, :] = 0
            for _ in range(2):
                t = np.random.randint(0, 16)
                t0 = np.random.randint(0, x.shape[2] - t + 1)
                x[:, :, t0:t0 + t] = 0
        return x, int(self.labels[i])


def sliding_windows(spec, window, hop):
    starts = range(0, spec.shape[-1] - window + 1, hop)
    return torch.stack([spec[..., s:s + window] for s in starts])


@torch.no_grad()
def predict(model, specs, indices, window, hop):
    """Probabilité « Anormal » par enregistrement : moyenne sur toutes ses fenêtres."""
    model.eval()
    device = next(model.parameters()).device
    windows = [sliding_windows(specs[i], window, hop) for i in indices]
    owner = torch.cat([torch.full((len(w),), k) for k, w in enumerate(windows)])
    windows = torch.cat(windows)
    p = torch.cat([torch.softmax(model(windows[s:s + 512].to(device)), dim=1)[:, 1].cpu()
                   for s in range(0, len(windows), 512)])
    sums = torch.zeros(len(indices)).index_add_(0, owner, p)
    return (sums / torch.bincount(owner, minlength=len(indices))).numpy()


def metrics(y_true, probs, threshold=0.5):
    y_pred = (probs > threshold).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum()); tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum()); fn = int(((y_pred == 0) & (y_true == 1)).sum())
    se, sp = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    eps = 1e-7
    p = np.clip(probs, eps, 1 - eps)
    loss = float(-(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)).mean())
    return {"se": se, "sp": sp, "macc": (se + sp) / 2, "acc": (tp + tn) / len(y_true),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn, "loss": loss, "threshold": threshold}


def train_one(seed, specs, labels, train_idx, val_idx, cfg, args, log=print):
    torch.manual_seed(seed)
    np.random.seed(seed)

    window = round(WINDOW_S * cfg.frames_per_second)
    hop = round(EVAL_HOP_S * cfg.frames_per_second)
    loader = DataLoader(RandomCropDataset(specs, labels, train_idx, window, args.crops, not args.no_specaug),
                        batch_size=args.batch, shuffle=True, drop_last=True)

    model = ResCNN2D(in_channels=specs[0].shape[0], widths=tuple(args.widths), dropout=args.dropout).to(DEVICE)
    # Moyenne exponentielle des poids (EMA) : c'est ce modèle « lissé » qui est évalué et conservé
    ema = (torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(args.ema), use_buffers=True)
        if args.ema > 0 else None)
    n_pos = int((labels[train_idx] == 1).sum()); n_neg = len(train_idx) - n_pos
    class_weights = torch.tensor([1.0, n_neg / n_pos], device=DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, pct_start=0.15,
                                                    total_steps=args.epochs * len(loader))

    history, best, best_state = [], None, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total, count = time.time(), 0.0, 0
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            if args.mixup > 0:
                lam = float(np.random.beta(args.mixup, args.mixup))
                perm = torch.randperm(len(y), device=DEVICE)
                x = lam * x + (1 - lam) * x[perm]
                logits = model(x)
                loss = (lam * F.cross_entropy(logits, y, weight=class_weights, label_smoothing=args.smoothing)
                        + (1 - lam) * F.cross_entropy(logits, y[perm], weight=class_weights,
                                                      label_smoothing=args.smoothing))
            else:
                loss = F.cross_entropy(model(x), y, weight=class_weights, label_smoothing=args.smoothing)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if ema is not None:
                ema.update_parameters(model)
            scheduler.step()
            total += loss.item() * len(y); count += len(y)

        evaluated = ema.module if ema is not None else model
        val = metrics(labels[val_idx], predict(evaluated, specs, val_idx, window, hop))
        history.append({"epoch": epoch, "train_loss": total / count, "val_loss": val["loss"],
                        "val_se": val["se"], "val_sp": val["sp"], "val_macc": val["macc"],
                        "val_acc": val["acc"], "lr": scheduler.get_last_lr()[0]})
        # Sélection du modèle : meilleure MAcc de validation (à égalité, la plus faible perte)
        key = (round(val["macc"], 4), -val["loss"])
        if epoch >= args.min_epochs and (best is None or key > best[0]):
            best, best_state = (key, epoch), copy.deepcopy(evaluated.state_dict())
        log(f"  seed {seed} | epoch {epoch:3d}/{args.epochs} | loss {total / count:.4f} | "
            f"val Se {val['se']:.3f} Sp {val['sp']:.3f} MAcc {val['macc']:.4f} | {time.time() - t0:.1f}s")

    model.load_state_dict(best_state)
    return model.cpu(), history, best[1]


def make_jobs(args, labels, subsets, train_idx, val_idx):
    """Liste des modèles à entraîner : (nom, seed, indices d'entraînement, indices de validation)."""
    if args.cv:
        # Validation croisée sur entraînement + validation (2 754 enregistrements), test intact.
        # Plis stratifiés par sous-base ET par classe.
        trainval = np.sort(np.concatenate([train_idx, val_idx]))
        strata = [f"{subsets[i]}{labels[i]}" for i in trainval]
        folds = list(StratifiedKFold(n_splits=args.cv, shuffle=True, random_state=0).split(trainval, strata))
        chosen = args.folds if args.folds is not None else range(args.cv)
        return [(f"fold{k}", k, trainval[folds[k][0]], trainval[folds[k][1]]) for k in chosen]
    return [(f"seed{s}", s, train_idx, val_idx) for s in args.seeds]


def summarize(runs, labels, split, config, n_parameters, cv):
    """Ensemble = moyenne des probabilités des modèles ; en validation croisée, métriques hors-pli (OOF)."""
    test_idx = np.array(split["test"])
    p_test = np.mean([r["p_test"] for r in runs], axis=0)
    ensemble = {"test": metrics(labels[test_idx], p_test), "p_test": p_test.tolist()}
    if cv:
        oof_idx = np.concatenate([r["val_idx"] for r in runs])
        oof_p = np.concatenate([r["p_val"] for r in runs])
        ensemble["oof"] = metrics(labels[oof_idx], oof_p)
        ensemble["oof_idx"] = oof_idx.tolist(); ensemble["oof_p"] = oof_p.tolist()
    else:
        p_val = np.mean([r["p_val"] for r in runs], axis=0)
        ensemble["val"] = metrics(labels[np.array(split["val"])], p_val); ensemble["p_val"] = p_val.tolist()
    return {"config": config, "n_parameters": n_parameters, "split": split, "runs": runs, "ensemble": ensemble}


def print_summary(summary):
    runs, e = summary["runs"], summary["ensemble"]
    test_maccs = [r["test"]["macc"] for r in runs]
    print(f"\nParamètres par modèle : {summary['n_parameters']:,}")
    print(f"MAcc test par modèle : {np.mean(test_maccs):.4f} ± {np.std(test_maccs):.4f}")
    if "oof" in e:
        o = e["oof"]
        print(f"VALIDATION CROISÉE (hors-pli, {o['tp'] + o['tn'] + o['fp'] + o['fn']} enr.) : "
              f"Se {o['se']:.3f} Sp {o['sp']:.3f} MAcc {o['macc']:.4f} Acc {o['acc']:.4f}")
    t = e["test"]
    print(f"ENSEMBLE ({len(runs)} modèles) TEST : Se {t['se']:.3f} Sp {t['sp']:.3f} "
          f"MAcc {t['macc']:.4f} Acc {t['acc']:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--cv", type=int, default=0, help="nombre de plis de validation croisée (0 = partition fixe)")
    parser.add_argument("--folds", type=int, nargs="+", default=None, help="plis à entraîner (défaut : tous)")
    parser.add_argument("--merge", type=str, nargs="+", default=None,
                        help="fusionne des dossiers de résultats (plis lancés en parallèle) dans --out")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--min-epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--crops", type=int, default=4, help="fenêtres par enregistrement et par époque")
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--wd", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--smoothing", type=float, default=0.05)
    parser.add_argument("--mixup", type=float, default=0.0)
    parser.add_argument("--ema", type=float, default=0.998, help="décroissance de l'EMA des poids (0 = désactivée)")
    parser.add_argument("--widths", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--no-specaug", action="store_true")
    parser.add_argument("--n-mels", type=int, default=32)
    parser.add_argument("--fmax", type=float, default=400.0)
    parser.add_argument("--no-deltas", action="store_true")
    parser.add_argument("--out", type=str, default=str(OUT_DIR))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    out = Path(args.out); (out / "checkpoints").mkdir(parents=True, exist_ok=True)

    if args.merge:
        parts = [json.load(open(Path(d) / "results.json")) for d in args.merge]
        runs = sorted([r for p in parts for r in p["runs"]], key=lambda r: r["name"])
        for d, p in zip(args.merge, parts):
            for r in p["runs"]:
                shutil.copy(Path(d) / "checkpoints" / f"rescnn2d_{r['name']}.pt", out / "checkpoints")
        cache = build_cache(FeatureConfig(**parts[0]["config"]["features"]))
        config = {**parts[0]["config"], "folds": None, "seeds": sorted({r["seed"] for r in runs}), "out": args.out}
        summary = summarize(runs, cache["labels"], parts[0]["split"], config, parts[0]["n_parameters"],
                            bool(config["cv"]))
        json.dump(summary, open(out / "results.json", "w"), indent=1)
        print_summary(summary)
        return

    cfg = FeatureConfig(n_mels=args.n_mels, f_max=args.fmax, deltas=not args.no_deltas)
    cache = build_cache(cfg)
    specs, labels, subsets = cache["specs"], cache["labels"], cache["subsets"]
    train_idx, val_idx, test_idx = split_indices(labels)
    print(f"Entraînement : {len(train_idx)}  Validation : {len(val_idx)}  Test : {len(test_idx)}")

    window = round(WINDOW_S * cfg.frames_per_second)
    hop = round(EVAL_HOP_S * cfg.frames_per_second)
    runs = []
    for name, seed, tr, va in make_jobs(args, labels, subsets, train_idx, val_idx):
        print(f"{name} : {len(tr)} enregistrements d'entraînement, {len(va)} de validation")
        model, history, best_epoch = train_one(seed, specs, labels, tr, va, cfg, args)
        torch.save(model.state_dict(), out / "checkpoints" / f"rescnn2d_{name}.pt")
        p_val = predict(model, specs, va, window, hop)
        p_test = predict(model, specs, test_idx, window, hop)
        run = {"name": name, "seed": seed, "best_epoch": best_epoch, "history": history,
               "val_idx": va.tolist(), "val": metrics(labels[va], p_val), "test": metrics(labels[test_idx], p_test),
               "p_val": p_val.tolist(), "p_test": p_test.tolist()}
        runs.append(run)
        print(f"{name} (époque {best_epoch}) | val MAcc {run['val']['macc']:.4f} | "
              f"TEST Se {run['test']['se']:.3f} Sp {run['test']['sp']:.3f} "
              f"MAcc {run['test']['macc']:.4f} Acc {run['test']['acc']:.4f}")

    split = {"train": train_idx.tolist(), "val": val_idx.tolist(), "test": test_idx.tolist()}
    config = {**vars(args), "features": cache["config"]}
    summary = summarize(runs, labels, split, config, count_parameters(model), bool(args.cv))
    with open(out / "results.json", "w") as f:
        json.dump(summary, f, indent=1)
    print_summary(summary)


if __name__ == "__main__":
    main()
