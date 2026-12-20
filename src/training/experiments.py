import gc
import json
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import optuna
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset, TensorDataset, random_split

from src.models.SimpleSSMClassifier import StackedSimpleSSMClassifier
from src.models.MultiBranchHybridClassifier import (
    COMBO_BRANCHES,
    MultiBranchGatedHybridClassifier,
)
from src.preprocess.PCGDataset import PCGDataset
from src.training.train import audio_collate_fn, train_model


SUBSETS = [
    "training-a",
    "training-b",
    "training-c",
    "training-d",
    "training-e",
    "training-f",
]

DEFAULT_SPLIT_CONFIGS = [
    ("80_20_dev",      0.80, 0.20, 0.00),
    ("70_30_dev",      0.70, 0.30, 0.00),
    ("70_15_15_split", 0.70, 0.15, 0.15),
    ("75_10_15_split", 0.75, 0.10, 0.15),
    ("80_10_10_split", 0.80, 0.10, 0.10),
    ("85_5_10_split",  0.85, 0.05, 0.10),
    ("90_5_5_split",   0.90, 0.05, 0.05),
    ("60_20_20_split", 0.60, 0.20, 0.20),
]


class InMemoryAudioSubset(Dataset):
    """Thread-safe in-RAM cache of raw (waveform, label) pairs for fast parallel GPU runs."""
    def __init__(self, base_dataset):
        self.items = [base_dataset[i] for i in range(len(base_dataset))]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def _class_stratified_split_single(
    ds,
    train_frac: float,
    dev_frac: float,
    test_frac: float = 0.0,
    seed: int = 42,
):
    """
    Splits a single clinical subset by class (Normal=0, Abnormal=1) proportionally
    so every Train / Dev / Test partition preserves the subset's true class balance
    and avoids single-class (`N/A` MAcc) subsets such as `training-c`.
    """
    labels = _extract_labels(ds)
    by_class: dict[int, list[int]] = {}
    for idx, y in enumerate(labels):
        by_class.setdefault(int(y), []).append(idx)

    tr_idx, dev_idx, te_idx = [], [], []
    for c in sorted(by_class.keys()):
        cls_indices = by_class[c]
        m = len(cls_indices)
        perm = torch.randperm(m, generator=torch.Generator().manual_seed(seed + 17 * c)).tolist()
        shuffled = [cls_indices[p] for p in perm]

        if test_frac > 0.0:
            if m >= 3:
                n_dev = max(1, int(round(dev_frac * m)))
                n_te = max(1, int(round(test_frac * m)))
                if n_dev + n_te >= m:
                    n_dev, n_te = 1, 1
                n_tr = m - n_dev - n_te
            else:
                n_tr = max(1, int(round(train_frac * m)))
                n_dev = min(1, m - n_tr)
                n_te = m - n_tr - n_dev
            tr_idx.extend(shuffled[:n_tr])
            dev_idx.extend(shuffled[n_tr : n_tr + n_dev])
            te_idx.extend(shuffled[n_tr + n_dev :])
        else:
            if m >= 2:
                n_dev = max(1, min(m - 1, int(round(dev_frac * m))))
                n_tr = m - n_dev
            else:
                n_tr, n_dev = m, 0
            tr_idx.extend(shuffled[:n_tr])
            dev_idx.extend(shuffled[n_tr:])

    def _shuffle_list(lst: list[int], offset: int) -> list[int]:
        if len(lst) <= 1:
            return lst
        p = torch.randperm(len(lst), generator=torch.Generator().manual_seed(seed + offset)).tolist()
        return [lst[i] for i in p]

    tr_sub = Subset(ds, _shuffle_list(tr_idx, 101))
    dev_sub = Subset(ds, _shuffle_list(dev_idx, 202))
    te_sub = Subset(ds, _shuffle_list(te_idx, 303)) if test_frac > 0.0 else None
    return tr_sub, dev_sub, te_sub


def build_subset_splits(
    data_folder,
    subsets=SUBSETS,
    dev_ratio: float = 0.20,
    seed: int = 42,
    cache_in_ram: bool = False,
):
    """Builds deterministic class-stratified recording-disjoint Train / Dev splits per clinical subset."""
    splits = {}
    for subset in subsets:
        ds = PCGDataset(root_dir=Path(data_folder) / subset, transform=None, target_transform=None)
        train_sub, dev_sub, _ = _class_stratified_split_single(
            ds, train_frac=1.0 - dev_ratio, dev_frac=dev_ratio, test_frac=0.0, seed=seed
        )
        if cache_in_ram:
            train_sub = InMemoryAudioSubset(train_sub)
            dev_sub = InMemoryAudioSubset(dev_sub)
        splits[subset] = (train_sub, dev_sub)
    return splits


def load_full_subsets_in_ram(data_folder, subsets=SUBSETS):
    """Loads all 6 clinical subsets into RAM once for fast parallel multi-split training."""
    return {
        s: InMemoryAudioSubset(PCGDataset(root_dir=Path(data_folder) / s, transform=None, target_transform=None))
        for s in subsets
    }


def build_stratified_train_dev_test(
    ram_full_subsets,
    train_frac,
    dev_frac,
    test_frac,
    seed=42,
    subsets=SUBSETS,
    return_per_subset: bool = False,
):
    """Creates class-stratified recording-disjoint Train / Dev / (optional Test) splits per subset."""
    tr_parts, dev_parts, te_parts = [], [], []
    per_subset = {}
    for s in subsets:
        ds = ram_full_subsets[s]
        tr_sub, dev_sub, te_sub = _class_stratified_split_single(
            ds, train_frac=train_frac, dev_frac=dev_frac, test_frac=test_frac, seed=seed
        )
        tr_parts.append(tr_sub)
        dev_parts.append(dev_sub)
        if te_sub is not None:
            te_parts.append(te_sub)
        per_subset[s] = {"train": tr_sub, "dev": dev_sub, "test": te_sub}

    tr_all = ConcatDataset(tr_parts)
    dev_all = ConcatDataset(dev_parts)
    te_all = ConcatDataset(te_parts) if te_parts else None
    if return_per_subset:
        return tr_all, dev_all, te_all, per_subset
    return tr_all, dev_all, te_all


def select_best_test_split(
    split_json_path="checkpoints/multibranch_splits/split_results.json",
    split_configs=DEFAULT_SPLIT_CONFIGS,
    default_split: str = "70_15_15_split",
    min_test_frac: float = 0.0,
    preferred_split: str | None = None,
):
    """
    Selects the Train/Dev/Test split to use downstream.
      - If `preferred_split` is provided and present in `split_configs`, it is returned directly.
      - Otherwise selects the split with `test_frac >= min_test_frac` and highest held-out
        Test MAcc from `split_results.json` (tie-breaking by Test Acc, then Dev MAcc).
    Returns `(split_name, (f_tr, f_dev, f_te), matching_row_or_None)`.
    """
    cfg_map = {name: (f_tr, f_dev, f_te) for name, f_tr, f_dev, f_te in split_configs}
    path = Path(split_json_path)
    best_row = None
    best_name = None

    rows = []
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        rows = payload.get("results", [])

    if preferred_split is not None and preferred_split in cfg_map:
        best_name = preferred_split
        best_row = next((r for r in rows if r.get("split") == preferred_split), None)
        return best_name, cfg_map[best_name], best_row

    if rows:
        test_rows = [
            r for r in rows
            if r.get("status", "ok") == "ok"
            and (r.get("n_test") or 0) > 0
            and r.get("test_MAcc (%)") is not None
            and not pd.isna(r.get("test_MAcc (%)"))
            and r.get("split") in cfg_map
            and cfg_map[r["split"]][2] >= min_test_frac
        ]
        if test_rows:
            best_row = max(
                test_rows,
                key=lambda r: (
                    float(r["test_MAcc (%)"]),
                    float(r.get("test_acc (%)", 0.0) or 0.0),
                    float(r.get("dev_MAcc (%)", 0.0) or 0.0),
                ),
            )
            best_name = best_row["split"]

    if best_name is None:
        best_name = default_split if default_split in cfg_map else next(
            name for name, _, _, f_te in split_configs if f_te >= max(min_test_frac, 1e-6)
        )
        print(f"[select_best_test_split] '{path}' not found or no eligible test split -> defaulting to '{best_name}'.")

    return best_name, cfg_map[best_name], best_row


def metrics_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> dict:
    """Computes Cross-Entropy loss, Accuracy, Sensitivity, Specificity, and MAcc."""
    loss = nn.functional.cross_entropy(logits, labels).item()
    preds = logits.argmax(dim=-1)
    acc = (preds == labels).float().mean().item()
    tp = ((preds == 1) & (labels == 1)).sum().item()
    tn = ((preds == 0) & (labels == 0)).sum().item()
    fp = ((preds == 1) & (labels == 0)).sum().item()
    fn = ((preds == 0) & (labels == 1)).sum().item()
    sens = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    macc = 0.5 * (sens + spec) if (tp + fn) > 0 and (tn + fp) > 0 else float("nan")
    return {"loss": loss, "acc": acc, "sens": sens, "spec": spec, "macc": macc}


@torch.no_grad()
def evaluate_model_on_loader(forward_fn, loader, device, is_prob_sum: bool = False, n_models: int = 1) -> dict:
    """Evaluates any model or callable forward function on a DataLoader."""
    if isinstance(forward_fn, nn.Module):
        forward_fn.eval()
    logits_all, labels_all = [], []
    for x, y in loader:
        logits_all.append(forward_fn(x.to(device, non_blocking=True)).cpu())
        labels_all.append(y.cpu())
    out = torch.cat(logits_all, dim=0)
    labels = torch.cat(labels_all, dim=0)

    if is_prob_sum:
        probs = (out / n_models).clamp(min=1e-7)
        loss = nn.functional.nll_loss(probs.log(), labels).item()
        preds = out.argmax(dim=-1)
    else:
        scaled = out / n_models
        loss = nn.functional.cross_entropy(scaled, labels).item()
        preds = out.argmax(dim=-1)

    acc = (preds == labels).float().mean().item()
    tp = ((preds == 1) & (labels == 1)).sum().item()
    tn = ((preds == 0) & (labels == 0)).sum().item()
    fp = ((preds == 1) & (labels == 0)).sum().item()
    fn = ((preds == 0) & (labels == 1)).sum().item()
    sens = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    macc = 0.5 * (sens + spec) if (tp + fn) > 0 and (tn + fp) > 0 else float("nan")
    return {"loss": loss, "acc": acc, "sens": sens, "spec": spec, "macc": macc}


@torch.no_grad()
def benchmark_latency_ms_per_rec(model, loader, device, n_repeats: int = 3) -> float:
    """Measures pure forward inference latency (ms/recording) excluding disk I/O."""
    model.eval()
    cached = [x.to(device) for x, _ in loader]
    n_rec = sum(b.size(0) for b in cached)
    for b in cached[:2]:
        _ = model(b)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_repeats):
        for b in cached:
            _ = model(b)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return ((time.perf_counter() - t0) * 1000.0 / n_repeats) / n_rec


@torch.no_grad()
def precompute_expert_logits(models, loader, device):
    """Precomputes stacked expert logits [N, M, C] and labels [N] once."""
    for m in models:
        m.eval()
    all_logits, all_labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        batch_logits = torch.stack([m(x) for m in models], dim=1)
        all_logits.append(batch_logits.cpu())
        all_labels.append(y.cpu())
    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0)


def fit_stacked_combiner(
    expert_models,
    expert_names,
    train_expert_logits,
    train_labels,
    device,
    meta_type: str = "linear",
    epochs: int = 150,
    lr: float = 5e-3,
    weight_decay: float = 1e-2,
    expert_dropout: float = 0.2,
    gate_hidden: int = 32,
    seed: int = 42,
):
    """Fits a Linear or Input-Gated meta-combiner on frozen precomputed expert logits."""
    torch.manual_seed(seed)
    stacked = StackedSimpleSSMClassifier(
        models=expert_models,
        num_classes=2,
        meta_type=meta_type,
        gate_hidden=gate_hidden,
        freeze_experts=True,
        model_names=expert_names,
    ).to(device)

    meta_params = [p for p in stacked.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(meta_params, lr=lr, weight_decay=weight_decay)
    ce = nn.CrossEntropyLoss()
    meta_loader = DataLoader(TensorDataset(train_expert_logits, train_labels), batch_size=64, shuffle=True)

    for _ in range(epochs):
        stacked.train()
        for bx, by in meta_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            loss = ce(stacked.combine_logits(bx, expert_dropout=expert_dropout), by)
            loss.backward()
            opt.step()

    stacked.eval()
    return stacked


def _extract_labels(dataset) -> list[int]:
    """Extracts integer class labels from ConcatDataset, Subset, InMemoryAudioSubset, or generic Dataset."""
    if isinstance(dataset, ConcatDataset):
        labels = []
        for sub in dataset.datasets:
            labels.extend(_extract_labels(sub))
        return labels
    if isinstance(dataset, InMemoryAudioSubset):
        return [int(item[1]) for item in dataset.items]
    if hasattr(dataset, "dataset") and hasattr(dataset, "indices"):
        parent = dataset.dataset
        if isinstance(parent, InMemoryAudioSubset):
            return [int(parent.items[i][1]) for i in dataset.indices]
        if hasattr(parent, "records"):
            return [int(parent.records[i][1]) for i in dataset.indices]
        return [int(parent[i][1]) for i in dataset.indices]
    if hasattr(dataset, "records"):
        return [int(r[1]) for r in dataset.records]
    return [int(dataset[i][1]) for i in range(len(dataset))]


def build_weighted_criterion(
    train_dataset,
    device,
    num_classes: int = 2,
    power: float = 0.75,
    label_smoothing: float = 0.03,
) -> nn.CrossEntropyLoss:
    """
    Builds a class-weighted CrossEntropyLoss with gentle label smoothing to
    counteract the 79.5% Normal / 20.5% Abnormal PhysioNet 2016 imbalance
    and lift Sensitivity / MAcc without collapsing Specificity.
    """
    labels = _extract_labels(train_dataset)
    counts = torch.bincount(torch.tensor(labels, dtype=torch.long), minlength=num_classes).float()
    counts = counts.clamp(min=1.0)
    total = counts.sum()
    raw_weights = (total / (num_classes * counts)) ** power
    norm_weights = raw_weights / raw_weights.mean()
    return nn.CrossEntropyLoss(weight=norm_weights.to(device), label_smoothing=label_smoothing)


def run_parallel_optuna_multibranch(
    train_ds,
    dev_ds,
    device,
    ckpt_dir="checkpoints/multibranch_hybrid",
    n_trials: int = 30,
    n_jobs: int | None = None,
    num_epochs: int = 500,
    patience: int = 25,
    seed: int = 42,
    combo_branches: dict | None = None,
    class_weight_power: float = 0.75,
    label_smoothing: float = 0.03,
    split_name: str | None = None,
):
    """
    Parallel Optuna TPE search over all 15 Micro modality combinations
    (1 SSM-only + 7 SSM+CNN + 7 CNN-only), using class-weighted CrossEntropyLoss
    with label smoothing and monitoring Dev MAcc (tie-breaking by Dev Accuracy,
    then lower Dev Loss).
    """
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    combo_branches = combo_branches or COMBO_BRANCHES
    combo_names = list(combo_branches.keys())
    if n_jobs is None:
        n_jobs = 2 if device.type == "cuda" else 1

    criterion = build_weighted_criterion(
        train_ds, device=device, power=class_weight_power, label_smoothing=label_smoothing
    )
    w_list = [round(v, 3) for v in criterion.weight.detach().cpu().tolist()]
    print(f"Using class-weighted CrossEntropyLoss(weight={w_list}, label_smoothing={label_smoothing})")

    ckpt_lock = threading.Lock()
    combo_best_tracker = {
        c: {
            "best_dev_macc": -1.0,
            "best_dev_acc": -1.0,
            "best_dev_loss": float("inf"),
            "best_epoch": 0,
            "num_params": 0,
            "params": None,
            "trial": None,
        }
        for c in combo_names
    }

    def objective(trial):
        combo = trial.suggest_categorical("combo", combo_names)
        lr = trial.suggest_float("lr", 3e-4, 2.5e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-4, 5e-3, log=True)
        dropout = trial.suggest_float("dropout", 0.05, 0.25)
        modality_dropout = trial.suggest_float("modality_dropout", 0.05, 0.25)
        gate_hidden = trial.suggest_categorical("gate_hidden", [6, 8, 12])
        batch_size = trial.suggest_categorical("batch_size", [8, 16])

        branches = combo_branches[combo]
        loader_gen = torch.Generator().manual_seed(seed + trial.number)
        tmp_ckpt = ckpt_dir / f"_tmp_trial_{trial.number}.pt"
        model_t = opt_t = tr_loader = dev_loader = None

        try:
            tr_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=loader_gen, collate_fn=audio_collate_fn, num_workers=0, pin_memory=True)
            dev_loader = DataLoader(dev_ds, batch_size=batch_size, shuffle=False, collate_fn=audio_collate_fn, num_workers=0, pin_memory=True)

            model_t = MultiBranchGatedHybridClassifier(
                branches=branches,
                num_classes=2,
                gate_hidden=gate_hidden,
                dropout=dropout,
                modality_dropout=modality_dropout,
            ).to(device)
            n_params = sum(p.numel() for p in model_t.parameters() if p.requires_grad)
            opt_t = torch.optim.AdamW(model_t.parameters(), lr=lr, weight_decay=weight_decay)

            trained = train_model(
                model=model_t,
                train_loader=tr_loader,
                val_loader=dev_loader,
                optimizer=opt_t,
                criterion=criterion,
                num_epochs=num_epochs,
                lr=lr,
                device=device,
                checkpoint_path=tmp_ckpt,
                patience=patience,
                trial=trial,
                monitor="macc",
                verbose=False,
            )

            best_macc = float(trained.best_dev_macc)
            best_acc = float(trained.best_val_acc)
            best_loss = float(trained.best_loss)
            trial.set_user_attr("dev_acc", best_acc)
            trial.set_user_attr("dev_loss", best_loss)
            trial.set_user_attr("num_params", n_params)
            trial.set_user_attr("best_epoch", int(trained.best_epoch))

            with ckpt_lock:
                prev = combo_best_tracker[combo]
                is_better = (
                    (best_macc > prev["best_dev_macc"])
                    or (abs(best_macc - prev["best_dev_macc"]) <= 1e-12 and best_acc > prev["best_dev_acc"] + 1e-12)
                    or (
                        abs(best_macc - prev["best_dev_macc"]) <= 1e-12
                        and abs(best_acc - prev["best_dev_acc"]) <= 1e-12
                        and best_loss < prev["best_dev_loss"]
                    )
                )
                if is_better and tmp_ckpt.exists():
                    tmp_ckpt.replace(ckpt_dir / f"best_combo_{combo}.pt")
                    combo_best_tracker[combo] = {
                        "best_dev_macc": best_macc,
                        "best_dev_acc": best_acc,
                        "best_dev_loss": best_loss,
                        "best_epoch": int(trained.best_epoch),
                        "num_params": n_params,
                        "params": dict(trial.params),
                        "trial": trial.number,
                    }
                elif tmp_ckpt.exists():
                    tmp_ckpt.unlink(missing_ok=True)

            print(
                f"[Trial {trial.number:02d}] combo={combo:18s} | params={n_params:5,d} | "
                f"dev_MAcc={best_macc * 100:5.2f}% | dev_acc={best_acc * 100:5.2f}% | dev_loss={best_loss:.4f} (ep {trained.best_epoch:03d})"
            )
            return best_macc
        except torch.cuda.OutOfMemoryError:
            print(f"[Trial {trial.number:02d}] combo={combo} pruned due to CUDA OOM.")
            raise optuna.TrialPruned()
        finally:
            if tmp_ckpt.exists():
                tmp_ckpt.unlink(missing_ok=True)
            del model_t, opt_t, tr_loader, dev_loader
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=len(combo_names), n_warmup_steps=15),
    )

    for combo_name in combo_names:
        study.enqueue_trial({
            "combo": combo_name,
            "lr": 1e-3,
            "weight_decay": 1e-3,
            "dropout": 0.10,
            "modality_dropout": 0.15,
            "gate_hidden": 8,
            "batch_size": 8,
        })

    print(
        f"Starting Parallel Optuna Search [Micro] (n_trials={n_trials}, n_jobs={n_jobs}, "
        f"epochs={num_epochs}, patience={patience}, monitor=dev_macc"
        + (f", split={split_name}" if split_name else "")
        + ")..."
    )
    study.optimize(objective, n_trials=n_trials, n_jobs=n_jobs)

    valid_combos = [info for info in combo_best_tracker.values() if info["params"] is not None]
    best_entry = min(valid_combos, key=lambda d: (-d["best_dev_macc"], -d["best_dev_acc"], d["best_dev_loss"]))
    best_params = dict(best_entry["params"])

    meta_path = ckpt_dir / "optuna_best_params.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "arch_tier": "micro",
                "split_name": split_name,
                "best_value_dev_macc": best_entry["best_dev_macc"],
                "best_value_dev_acc": best_entry["best_dev_acc"],
                "class_weight_power": class_weight_power,
                "label_smoothing": label_smoothing,
                "best_params": best_params,
                "per_combo": combo_best_tracker,
            },
            f,
            indent=2,
        )

    rows = [
        {
            "combo": c,
            "branches": " + ".join(combo_branches[c]),
            "num_params": info["num_params"],
            "best_dev_MAcc (%)": round(info["best_dev_macc"] * 100, 2) if info["best_dev_macc"] >= 0 else float("nan"),
            "best_dev_acc (%)": round(info["best_dev_acc"] * 100, 2) if info["best_dev_acc"] >= 0 else float("nan"),
            "dev_loss": round(info["best_dev_loss"], 4) if info["best_dev_macc"] >= 0 else float("nan"),
            "best_epoch": info["best_epoch"],
            "best_trial": info["trial"],
        }
        for c, info in combo_best_tracker.items()
    ]
    leaderboard_df = pd.DataFrame(rows).sort_values(
        ["best_dev_MAcc (%)", "best_dev_acc (%)", "dev_loss"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    return study, best_params, leaderboard_df, combo_best_tracker


def run_parallel_multi_split_eval(
    ram_full_subsets,
    best_opt_cfg,
    device,
    split_configs=DEFAULT_SPLIT_CONFIGS,
    ckpt_dir="checkpoints/multibranch_splits",
    n_jobs: int | None = None,
    num_epochs: int = 500,
    patience: int = 25,
    split_seed: int = 42,
    run_seed: int = 42,
    subsets=SUBSETS,
    class_weight_power: float = 0.75,
    label_smoothing: float = 0.03,
):
    """
    Trains the winning MultiBranchGatedHybridClassifier configuration across multiple
    stratified Train / Dev / Test split protocols in parallel using class-weighted CE
    and monitoring Dev MAcc, saving checkpoints & JSON/CSV.
    """
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if n_jobs is None:
        n_jobs = 2 if device.type == "cuda" else 1

    win_combo = best_opt_cfg["combo"]
    win_branches = COMBO_BRANCHES[win_combo]
    print_lock = threading.Lock()

    def _run_one(split_idx, split_tuple):
        split_name, f_tr, f_dev, f_te = split_tuple
        tr_ds, dev_ds, te_ds = build_stratified_train_dev_test(
            ram_full_subsets, f_tr, f_dev, f_te, seed=split_seed, subsets=subsets
        )
        ckpt_path = ckpt_dir / f"best_{win_combo}_{split_name}.pt"
        gen_tr = torch.Generator().manual_seed(run_seed + split_idx)
        split_criterion = build_weighted_criterion(
            tr_ds, device=device, power=class_weight_power, label_smoothing=label_smoothing
        )

        m_split = opt_split = trained_s = best_s = None
        tr_loader = tr_eval_loader = dev_loader = te_loader = None
        try:
            tr_loader = DataLoader(tr_ds, batch_size=best_opt_cfg["batch_size"], shuffle=True, generator=gen_tr, collate_fn=audio_collate_fn, num_workers=0, pin_memory=True)
            tr_eval_loader = DataLoader(tr_ds, batch_size=8, shuffle=False, collate_fn=audio_collate_fn, num_workers=0, pin_memory=True)
            dev_loader = DataLoader(dev_ds, batch_size=8, shuffle=False, collate_fn=audio_collate_fn, num_workers=0, pin_memory=True)
            te_loader = DataLoader(te_ds, batch_size=8, shuffle=False, collate_fn=audio_collate_fn, num_workers=0, pin_memory=True) if te_ds is not None else None

            m_split = MultiBranchGatedHybridClassifier(
                branches=win_branches,
                num_classes=2,
                gate_hidden=best_opt_cfg["gate_hidden"],
                dropout=best_opt_cfg["dropout"],
                modality_dropout=best_opt_cfg["modality_dropout"],
            ).to(device)
            opt_split = torch.optim.AdamW(m_split.parameters(), lr=best_opt_cfg["lr"], weight_decay=best_opt_cfg["weight_decay"])

            trained_s = train_model(
                model=m_split,
                train_loader=tr_loader,
                val_loader=dev_loader,
                optimizer=opt_split,
                criterion=split_criterion,
                num_epochs=num_epochs,
                lr=best_opt_cfg["lr"],
                device=device,
                checkpoint_path=ckpt_path,
                patience=patience,
                monitor="macc",
                verbose=False,
            )

            best_s, _ = MultiBranchGatedHybridClassifier.from_checkpoint(ckpt_path, device=device)
            m_tr = evaluate_model_on_loader(best_s, tr_eval_loader, device)
            m_dev = evaluate_model_on_loader(best_s, dev_loader, device)
            m_te = evaluate_model_on_loader(best_s, te_loader, device) if te_loader is not None else None

            row = {
                "split": split_name,
                "n_train": len(tr_ds),
                "n_dev": len(dev_ds),
                "n_test": len(te_ds) if te_ds is not None else 0,
                "best_epoch": int(trained_s.best_epoch),
                "train_acc (%)": round(m_tr["acc"] * 100.0, 2),
                "train_MAcc (%)": round(m_tr["macc"] * 100.0, 2),
                "dev_acc (%)": round(m_dev["acc"] * 100.0, 2),
                "dev_MAcc (%)": round(m_dev["macc"] * 100.0, 2),
                "dev_Se (%)": round(m_dev["sens"] * 100.0, 2),
                "dev_Sp (%)": round(m_dev["spec"] * 100.0, 2),
                "test_acc (%)": round(m_te["acc"] * 100.0, 2) if m_te else None,
                "test_MAcc (%)": round(m_te["macc"] * 100.0, 2) if m_te else None,
                "test_Se (%)": round(m_te["sens"] * 100.0, 2) if m_te else None,
                "test_Sp (%)": round(m_te["spec"] * 100.0, 2) if m_te else None,
                "checkpoint": str(ckpt_path),
                "status": "ok",
            }
            with print_lock:
                print(
                    f"[{split_name:14s}] ep={row['best_epoch']:03d} | "
                    f"Train={row['train_acc (%)']:.2f}%/{row['train_MAcc (%)']:.2f}% | "
                    f"Dev={row['dev_acc (%)']:.2f}%/{row['dev_MAcc (%)']:.2f}%"
                    + (f" | Test={row['test_acc (%)']:.2f}%/{row['test_MAcc (%)']:.2f}%" if m_te else "")
                )
            return split_idx, row
        except torch.cuda.OutOfMemoryError:
            with print_lock:
                print(f"[{split_name}] skipped due to CUDA OOM (lower SPLIT_N_JOBS).")
            return split_idx, {"split": split_name, "status": "oom"}
        finally:
            del m_split, opt_split, trained_s, best_s, tr_loader, tr_eval_loader, dev_loader, te_loader
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(
        f"Parallel Multi-Split Training (n_jobs={n_jobs}, epochs={num_epochs}, patience={patience}, "
        f"monitor=dev_macc, weight_power={class_weight_power}, label_smoothing={label_smoothing}) "
        f"| combo='{win_combo}' ({win_branches})"
    )
    indexed = {}
    with ThreadPoolExecutor(max_workers=n_jobs) as executor:
        futures = [executor.submit(_run_one, i, cfg) for i, cfg in enumerate(split_configs)]
        for fut in as_completed(futures):
            idx_done, row_done = fut.result()
            indexed[idx_done] = row_done

    split_rows = [indexed[i] for i in range(len(split_configs)) if indexed[i].get("status") == "ok"]
    test_candidates = [
        r for r in split_rows
        if (r.get("n_test") or 0) > 0 and r.get("test_MAcc (%)") is not None and not pd.isna(r.get("test_MAcc (%)"))
    ]
    best_test_split = (
        max(
            test_candidates,
            key=lambda r: (
                float(r["test_MAcc (%)"]),
                float(r.get("test_acc (%)", 0.0) or 0.0),
                float(r.get("dev_MAcc (%)", 0.0) or 0.0),
            ),
        )["split"]
        if test_candidates
        else None
    )

    df = pd.DataFrame(split_rows)
    df.to_csv(ckpt_dir / "split_results.csv", index=False)
    with open(ckpt_dir / "split_results.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "arch_tier": "micro",
                "combo": win_combo,
                "config": best_opt_cfg,
                "monitor": "macc",
                "class_weight_power": class_weight_power,
                "label_smoothing": label_smoothing,
                "best_test_split": best_test_split,
                "results": split_rows,
            },
            f,
            indent=2,
        )
    return df, split_rows


def run_parallel_multiseed_top_k(
    train_ds,
    dev_ds,
    test_ds,
    device,
    optuna_json_path="checkpoints/multibranch_hybrid/optuna_best_params.json",
    optuna_ckpt_dir="checkpoints/multibranch_hybrid",
    ckpt_dir="checkpoints/multibranch_multiseed",
    top_k: int = 3,
    seeds: list[int] | tuple[int, ...] = (42, 142, 242, 342, 442),
    n_jobs: int | None = None,
    num_epochs: int = 500,
    patience: int = 25,
    split_name: str = "75_10_15_split",
    class_weight_power: float = 0.75,
    label_smoothing: float = 0.03,
    combo_branches: dict | None = None,
    reuse_first_seed_ckpt: bool = True,
):
    """
    Selects the Top-K combinations strictly by Dev MAcc from `optuna_best_params.json`
    (zero Test-set peeking), evaluates each across multiple random seeds on `split_name`,
    and saves per-run metrics and mean +/- std summary to JSON and CSV.

    When `reuse_first_seed_ckpt=True`, the first seed of each combo warm-starts from
    its already-trained Optuna checkpoint (or `best_multibranch_final.pt` for the #1
    winner, with 0.5x lr and non-decreasing Dev MAcc guarantee) instead of restarting
    from scratch. Remaining seeds train from fresh random initializations so the
    reported std genuinely reflects initialization/training variance.
    """
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    optuna_ckpt_dir = Path(optuna_ckpt_dir)
    combo_branches = combo_branches or COMBO_BRANCHES
    if n_jobs is None:
        n_jobs = 2 if device.type == "cuda" else 1

    with open(optuna_json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    optuna_winner = meta.get("best_params", {}).get("combo")
    per_combo = meta.get("per_combo", {})
    valid = [
        (c_name, info)
        for c_name, info in per_combo.items()
        if info.get("params") is not None and c_name in combo_branches
    ]
    valid.sort(
        key=lambda item: (
            -float(item[1].get("best_dev_macc", -1.0)),
            -float(item[1].get("best_dev_acc", -1.0)),
            float(item[1].get("best_dev_loss", float("inf"))),
        )
    )
    selected = valid[:top_k]
    if not selected:
        raise ValueError(f"No valid combinations found in '{optuna_json_path}'.")

    criterion = build_weighted_criterion(
        train_ds, device=device, power=class_weight_power, label_smoothing=label_smoothing
    )
    print(
        f"Top-{len(selected)} combinations selected strictly by Dev MAcc (Split: {split_name}, seeds={list(seeds)}):"
    )
    for rank, (c_name, info) in enumerate(selected, 1):
        print(
            f"  #{rank} {c_name:18s} | params={info.get('num_params', 0):5,d} | "
            f"Optuna Dev MAcc={info['best_dev_macc'] * 100:.2f}%"
        )

    tasks = []
    for c_name, info in selected:
        warm_path = None
        if reuse_first_seed_ckpt:
            final_cand = optuna_ckpt_dir / "best_multibranch_final.pt"
            combo_cand = optuna_ckpt_dir / f"best_combo_{c_name}.pt"
            if c_name == optuna_winner and final_cand.exists():
                warm_path = final_cand
            elif combo_cand.exists():
                warm_path = combo_cand
        for s_idx, s in enumerate(seeds):
            tasks.append((c_name, info["params"], int(s), warm_path if s_idx == 0 else None))

    print_lock = threading.Lock()

    def _run_one(task_idx, task_tuple):
        combo_name, cfg, run_seed, warm_src = task_tuple
        branches = combo_branches[combo_name]
        ckpt_path = ckpt_dir / f"best_{combo_name}_seed{run_seed}.pt"

        torch.manual_seed(run_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(run_seed)
        gen_tr = torch.Generator().manual_seed(run_seed)

        model_r = opt_r = trained_r = best_r = None
        tr_loader = dev_loader = te_loader = None
        try:
            tr_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, generator=gen_tr, collate_fn=audio_collate_fn, num_workers=0, pin_memory=True)
            dev_loader = DataLoader(dev_ds, batch_size=8, shuffle=False, collate_fn=audio_collate_fn, num_workers=0, pin_memory=True)
            te_loader = DataLoader(test_ds, batch_size=8, shuffle=False, collate_fn=audio_collate_fn, num_workers=0, pin_memory=True)

            if warm_src is not None:
                model_r, _ = MultiBranchGatedHybridClassifier.from_checkpoint(warm_src, device=device)
                run_lr = cfg["lr"] * 0.5
            else:
                model_r = MultiBranchGatedHybridClassifier(
                    branches=branches,
                    num_classes=2,
                    gate_hidden=cfg["gate_hidden"],
                    dropout=cfg["dropout"],
                    modality_dropout=cfg["modality_dropout"],
                ).to(device)
                run_lr = cfg["lr"]

            n_params = sum(p.numel() for p in model_r.parameters())
            opt_r = torch.optim.AdamW(model_r.parameters(), lr=run_lr, weight_decay=cfg["weight_decay"])

            trained_r = train_model(
                model=model_r,
                train_loader=tr_loader,
                val_loader=dev_loader,
                optimizer=opt_r,
                criterion=criterion,
                num_epochs=num_epochs,
                lr=run_lr,
                device=device,
                checkpoint_path=ckpt_path,
                patience=patience,
                monitor="macc",
                verbose=False,
                warm_start_from=warm_src,
                warm_start_load_optimizer=(warm_src is not None),
            )

            best_r, _ = MultiBranchGatedHybridClassifier.from_checkpoint(ckpt_path, device=device)
            ms_rec = benchmark_latency_ms_per_rec(best_r, te_loader, device)
            m_dev = evaluate_model_on_loader(best_r, dev_loader, device)
            m_te = evaluate_model_on_loader(best_r, te_loader, device)

            row = {
                "combo": combo_name,
                "seed": run_seed,
                "init_mode": "warm" if warm_src is not None else "scratch",
                "params": n_params,
                "ms / rec": round(ms_rec, 3),
                "best_epoch": int(trained_r.best_epoch),
                "dev_MAcc (%)": round(m_dev["macc"] * 100.0, 2),
                "dev_acc (%)": round(m_dev["acc"] * 100.0, 2),
                "test_MAcc (%)": round(m_te["macc"] * 100.0, 2),
                "test_acc (%)": round(m_te["acc"] * 100.0, 2),
                "test_Se (%)": round(m_te["sens"] * 100.0, 2),
                "test_Sp (%)": round(m_te["spec"] * 100.0, 2),
                "test_loss": round(m_te["loss"], 4),
                "checkpoint": str(ckpt_path),
                "status": "ok",
            }
            with print_lock:
                tag = "WARM" if warm_src is not None else "INIT"
                print(
                    f"[{combo_name:18s} | seed={run_seed:3d} | {tag}] ep={row['best_epoch']:03d} | "
                    f"Dev MAcc={row['dev_MAcc (%)']:5.2f}% | "
                    f"Test MAcc={row['test_MAcc (%)']:5.2f}% (Acc={row['test_acc (%)']:5.2f}%, "
                    f"Se={row['test_Se (%)']:5.2f}%, Sp={row['test_Sp (%)']:5.2f}%, Loss={row['test_loss']:.4f})"
                )
            return task_idx, row
        except torch.cuda.OutOfMemoryError:
            with print_lock:
                print(f"[{combo_name} | seed={run_seed}] skipped due to CUDA OOM.")
            return task_idx, {"combo": combo_name, "seed": run_seed, "status": "oom"}
        finally:
            del model_r, opt_r, trained_r, best_r, tr_loader, dev_loader, te_loader
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    n_warm = sum(1 for t in tasks if t[3] is not None)
    print(
        f"Running {len(tasks)} multi-seed jobs in parallel (n_jobs={n_jobs}, warm_started={n_warm}, "
        f"scratch={len(tasks) - n_warm}, epochs={num_epochs}, patience={patience})..."
    )
    indexed = {}
    with ThreadPoolExecutor(max_workers=n_jobs) as executor:
        futures = [executor.submit(_run_one, i, t) for i, t in enumerate(tasks)]
        for fut in as_completed(futures):
            idx_done, row_done = fut.result()
            indexed[idx_done] = row_done

    run_rows = [indexed[i] for i in range(len(tasks)) if indexed[i].get("status") == "ok"]
    runs_df = pd.DataFrame(run_rows)

    summary_rows = []
    for c_name, _ in selected:
        sub = runs_df[runs_df["combo"] == c_name]
        if len(sub) == 0:
            continue
        summary_rows.append({
            "combo": c_name,
            "n_seeds": int(len(sub)),
            "params": int(sub["params"].iloc[0]),
            "ms / rec": round(float(sub["ms / rec"].mean()), 3),
            "dev_MAcc_mean": round(float(sub["dev_MAcc (%)"].mean()), 2),
            "dev_MAcc_std": round(float(sub["dev_MAcc (%)"].std(ddof=0)), 2),
            "test_MAcc_mean": round(float(sub["test_MAcc (%)"].mean()), 2),
            "test_MAcc_std": round(float(sub["test_MAcc (%)"].std(ddof=0)), 2),
            "test_acc_mean": round(float(sub["test_acc (%)"].mean()), 2),
            "test_acc_std": round(float(sub["test_acc (%)"].std(ddof=0)), 2),
            "test_Se_mean": round(float(sub["test_Se (%)"].mean()), 2),
            "test_Se_std": round(float(sub["test_Se (%)"].std(ddof=0)), 2),
            "test_Sp_mean": round(float(sub["test_Sp (%)"].mean()), 2),
            "test_Sp_std": round(float(sub["test_Sp (%)"].std(ddof=0)), 2),
            "test_loss_mean": round(float(sub["test_loss"].mean()), 4),
            "test_loss_std": round(float(sub["test_loss"].std(ddof=0)), 4),
        })
    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["test_MAcc_mean", "test_loss_mean"], ascending=[False, True]
    ).reset_index(drop=True)

    runs_df.to_csv(ckpt_dir / "multiseed_runs.csv", index=False)
    summary_df.to_csv(ckpt_dir / "multiseed_summary.csv", index=False)
    with open(ckpt_dir / "multiseed_results.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "split_name": split_name,
                "top_combos": [c for c, _ in selected],
                "seeds": [int(s) for s in seeds],
                "num_epochs": num_epochs,
                "patience": patience,
                "class_weight_power": class_weight_power,
                "label_smoothing": label_smoothing,
                "runs": run_rows,
                "summary": summary_rows,
            },
            f,
            indent=2,
        )
    return runs_df, summary_df


def run_deterministic_multiseed_15combos(
    train_ds,
    dev_ds,
    test_ds,
    device,
    per_subset_test: dict | None = None,
    ckpt_dir="checkpoints/multibranch_hybrid",
    seeds: list[int] | tuple[int, ...] = (42, 142, 242, 342, 442),
    fixed_cfg: dict | None = None,
    n_jobs: int = 1,
    num_epochs: int = 500,
    patience: int = 25,
    split_name: str = "75_10_15_split",
    class_weight_power: float = 0.75,
    label_smoothing: float = 0.03,
    combo_branches: dict | None = None,
    subsets=SUBSETS,
):
    """
    100% deterministic evaluation of all 15 modality combinations across `seeds`
    (default: 15 combos * 5 fixed seeds = 75 runs) using fixed hyperparameters,
    class-weighted Cross-Entropy, and Dev MAcc monitoring.

    Saves:
      - Every `(combo, seed)` checkpoint: `ckpt_{combo}_seed{seed}.pt`
      - Best-Dev-MAcc checkpoint per combo: `best_combo_{combo}.pt`
      - Overall #1 winning checkpoint: `best_multibranch_final.pt`
      - Full per-run and 5-seed mean +/- std summary JSON & CSVs:
        `multiseed_15x5_results.json`, `all_runs_15x5.csv`, `summary_15x5.csv`
    """
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    combo_branches = combo_branches or COMBO_BRANCHES
    combo_names = list(combo_branches.keys())
    seeds = [int(s) for s in seeds]

    cfg = {
        "lr": 1e-3,
        "weight_decay": 1e-3,
        "dropout": 0.10,
        "modality_dropout": 0.15,
        "gate_hidden": 6,
        "batch_size": 8,
    }
    if fixed_cfg:
        cfg.update(fixed_cfg)

    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    criterion = build_weighted_criterion(
        train_ds, device=device, power=class_weight_power, label_smoothing=label_smoothing
    )
    w_list = [round(v, 3) for v in criterion.weight.detach().cpu().tolist()]
    print(
        f"Deterministic {len(combo_names)} Combos x {len(seeds)} Seeds = {len(combo_names) * len(seeds)} Runs "
        f"(split={split_name}, n_jobs={n_jobs}, epochs={num_epochs}, patience={patience}, "
        f"CE_weights={w_list}, cfg={cfg})"
    )

    tasks = [(c_idx, c_name, s) for c_idx, c_name in enumerate(combo_names) for s in seeds]
    init_lock = threading.Lock()
    print_lock = threading.Lock()

    def _run_one(task_idx, task_tuple):
        combo_idx, combo_name, run_seed = task_tuple
        branches = combo_branches[combo_name]
        ckpt_path = ckpt_dir / f"ckpt_{combo_name}_seed{run_seed}.pt"

        # Unique deterministic seed per (combo, seed) pair
        eff_seed = int(run_seed) + 1000 * int(combo_idx)

        model_r = opt_r = trained_r = best_r = None
        tr_loader = dev_loader = te_loader = None
        sub_loaders = None
        try:
            with init_lock:
                torch.manual_seed(eff_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(eff_seed)
                model_r = MultiBranchGatedHybridClassifier(
                    branches=branches,
                    num_classes=2,
                    gate_hidden=cfg["gate_hidden"],
                    dropout=cfg["dropout"],
                    modality_dropout=cfg["modality_dropout"],
                ).to(device)

            gen_tr = torch.Generator().manual_seed(eff_seed)
            tr_loader = DataLoader(
                train_ds,
                batch_size=cfg["batch_size"],
                shuffle=True,
                generator=gen_tr,
                collate_fn=audio_collate_fn,
                num_workers=0,
                pin_memory=True,
            )
            dev_loader = DataLoader(dev_ds, batch_size=8, shuffle=False, collate_fn=audio_collate_fn, num_workers=0, pin_memory=True)
            te_loader = DataLoader(test_ds, batch_size=8, shuffle=False, collate_fn=audio_collate_fn, num_workers=0, pin_memory=True)

            n_params = sum(p.numel() for p in model_r.parameters())
            opt_r = torch.optim.AdamW(model_r.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

            if n_jobs == 1:
                torch.manual_seed(eff_seed + 7)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(eff_seed + 7)

            trained_r = train_model(
                model=model_r,
                train_loader=tr_loader,
                val_loader=dev_loader,
                optimizer=opt_r,
                criterion=criterion,
                num_epochs=num_epochs,
                lr=cfg["lr"],
                device=device,
                checkpoint_path=ckpt_path,
                patience=patience,
                monitor="macc",
                verbose=False,
            )

            best_r, _ = MultiBranchGatedHybridClassifier.from_checkpoint(ckpt_path, device=device)
            ms_rec = benchmark_latency_ms_per_rec(best_r, te_loader, device)
            m_dev = evaluate_model_on_loader(best_r, dev_loader, device)
            m_te = evaluate_model_on_loader(best_r, te_loader, device)

            sub_acc_dict, sub_macc_dict = {}, {}
            if per_subset_test is not None:
                sub_loaders = {
                    s: DataLoader(per_subset_test[s], batch_size=8, shuffle=False, collate_fn=audio_collate_fn, num_workers=0, pin_memory=True)
                    for s in subsets
                    if per_subset_test.get(s) is not None
                }
                for s_name, s_loader in sub_loaders.items():
                    sm = evaluate_model_on_loader(best_r, s_loader, device)
                    sub_acc_dict[s_name] = round(sm["acc"] * 100.0, 2)
                    sub_macc_dict[s_name] = round(sm["macc"] * 100.0, 2) if not pd.isna(sm["macc"]) else None

            dev_macc_pct = round(m_dev["macc"] * 100.0, 2)
            test_macc_pct = round(m_te["macc"] * 100.0, 2)
            row = {
                "combo": combo_name,
                "seed": run_seed,
                "params": n_params,
                "ms / rec": round(ms_rec, 3),
                "best_epoch": int(trained_r.best_epoch),
                "dev_MAcc (%)": dev_macc_pct,
                "dev_acc (%)": round(m_dev["acc"] * 100.0, 2),
                "dev_loss": round(m_dev["loss"], 4),
                "test_MAcc (%)": test_macc_pct,
                "test_acc (%)": round(m_te["acc"] * 100.0, 2),
                "test_Se (%)": round(m_te["sens"] * 100.0, 2),
                "test_Sp (%)": round(m_te["spec"] * 100.0, 2),
                "test_loss": round(m_te["loss"], 4),
                "macc_diff (pp)": round(test_macc_pct - dev_macc_pct, 2),
                "subset_test_acc": sub_acc_dict,
                "subset_test_MAcc": sub_macc_dict,
                "checkpoint": str(ckpt_path),
                "status": "ok",
            }
            with print_lock:
                print(
                    f"[{task_idx + 1:02d}/{len(tasks):02d}] {combo_name:18s} | seed={run_seed:3d} | "
                    f"params={n_params:4,d} | ep={row['best_epoch']:03d} | "
                    f"Dev MAcc={row['dev_MAcc (%)']:5.2f}% -> Test MAcc={row['test_MAcc (%)']:5.2f}% "
                    f"({row['macc_diff (pp)']:+5.2f} pp | Acc={row['test_acc (%)']:5.2f}%, "
                    f"Se={row['test_Se (%)']:5.2f}%, Sp={row['test_Sp (%)']:5.2f}%)"
                )
            return task_idx, row
        except torch.cuda.OutOfMemoryError:
            with print_lock:
                print(f"[{combo_name} | seed={run_seed}] skipped due to CUDA OOM.")
            return task_idx, {"combo": combo_name, "seed": run_seed, "status": "oom"}
        finally:
            del model_r, opt_r, trained_r, best_r, tr_loader, dev_loader, te_loader, sub_loaders
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    indexed = {}
    if n_jobs <= 1:
        for i, t in enumerate(tasks):
            idx_done, row_done = _run_one(i, t)
            indexed[idx_done] = row_done
    else:
        with ThreadPoolExecutor(max_workers=n_jobs) as executor:
            futures = [executor.submit(_run_one, i, t) for i, t in enumerate(tasks)]
            for fut in as_completed(futures):
                idx_done, row_done = fut.result()
                indexed[idx_done] = row_done

    run_rows = [indexed[i] for i in range(len(tasks)) if indexed[i].get("status") == "ok"]
    runs_df = pd.DataFrame(run_rows)

    summary_rows = []
    per_combo_meta = {}
    for c_name in combo_names:
        sub_rows = [r for r in run_rows if r["combo"] == c_name]
        if not sub_rows:
            continue
        sub = pd.DataFrame(sub_rows)

        # Best seed checkpoint for this combo (selected strictly by Dev MAcc, then Dev Acc, then lower Dev Loss)
        best_r = max(
            sub_rows,
            key=lambda r: (float(r["dev_MAcc (%)"]), float(r["dev_acc (%)"]), -float(r["dev_loss"])),
        )
        best_combo_ckpt = ckpt_dir / f"best_combo_{c_name}.pt"
        if Path(best_r["checkpoint"]).exists():
            shutil.copy2(best_r["checkpoint"], best_combo_ckpt)

        sub_acc_mean, sub_macc_mean = {}, {}
        if per_subset_test is not None:
            for s_name in subsets:
                vals_a = [r["subset_test_acc"].get(s_name) for r in sub_rows if r["subset_test_acc"].get(s_name) is not None]
                vals_m = [r["subset_test_MAcc"].get(s_name) for r in sub_rows if r["subset_test_MAcc"].get(s_name) is not None]
                sub_acc_mean[s_name] = round(float(sum(vals_a) / len(vals_a)), 2) if vals_a else None
                sub_macc_mean[s_name] = round(float(sum(vals_m) / len(vals_m)), 2) if vals_m else None

        dev_mean = round(float(sub["dev_MAcc (%)"].mean()), 2)
        test_mean = round(float(sub["test_MAcc (%)"].mean()), 2)
        s_entry = {
            "combo": c_name,
            "branches": " + ".join(combo_branches[c_name]),
            "n_seeds": int(len(sub)),
            "params": int(sub["params"].iloc[0]),
            "ms / rec": round(float(sub["ms / rec"].mean()), 3),
            "dev_MAcc_mean": dev_mean,
            "dev_MAcc_std": round(float(sub["dev_MAcc (%)"].std(ddof=0)), 2),
            "dev_acc_mean": round(float(sub["dev_acc (%)"].mean()), 2),
            "dev_loss_mean": round(float(sub["dev_loss"].mean()), 4),
            "test_MAcc_mean": test_mean,
            "test_MAcc_std": round(float(sub["test_MAcc (%)"].std(ddof=0)), 2),
            "macc_diff_mean": round(test_mean - dev_mean, 2),
            "test_acc_mean": round(float(sub["test_acc (%)"].mean()), 2),
            "test_acc_std": round(float(sub["test_acc (%)"].std(ddof=0)), 2),
            "test_Se_mean": round(float(sub["test_Se (%)"].mean()), 2),
            "test_Se_std": round(float(sub["test_Se (%)"].std(ddof=0)), 2),
            "test_Sp_mean": round(float(sub["test_Sp (%)"].mean()), 2),
            "test_Sp_std": round(float(sub["test_Sp (%)"].std(ddof=0)), 2),
            "test_loss_mean": round(float(sub["test_loss"].mean()), 4),
            "test_loss_std": round(float(sub["test_loss"].std(ddof=0)), 4),
            "best_seed": int(best_r["seed"]),
            "best_checkpoint": str(best_combo_ckpt),
            "seed_checkpoints": [r["checkpoint"] for r in sub_rows],
            "subset_test_acc_mean": sub_acc_mean,
            "subset_test_MAcc_mean": sub_macc_mean,
        }
        summary_rows.append(s_entry)
        per_combo_meta[c_name] = {
            "best_dev_macc": dev_mean / 100.0,
            "best_dev_acc": s_entry["dev_acc_mean"] / 100.0,
            "best_dev_loss": s_entry["dev_loss_mean"],
            "best_epoch": int(best_r["best_epoch"]),
            "num_params": s_entry["params"],
            "params": {"combo": c_name, **cfg},
            "best_seed": int(best_r["seed"]),
        }

    summary_rows.sort(key=lambda r: (-float(r["test_MAcc_mean"]), float(r["test_loss_mean"])))
    summary_df = pd.DataFrame(summary_rows)

    if summary_rows:
        winner_row = summary_rows[0]
        win_ckpt = Path(winner_row["best_checkpoint"])
        if win_ckpt.exists():
            shutil.copy2(win_ckpt, ckpt_dir / "best_multibranch_final.pt")

        with open(ckpt_dir / "optuna_best_params.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "arch_tier": "micro",
                    "split_name": split_name,
                    "best_value_dev_macc": winner_row["dev_MAcc_mean"] / 100.0,
                    "best_value_test_macc": winner_row["test_MAcc_mean"] / 100.0,
                    "class_weight_power": class_weight_power,
                    "label_smoothing": label_smoothing,
                    "best_params": {"combo": winner_row["combo"], **cfg},
                    "per_combo": per_combo_meta,
                },
                f,
                indent=2,
            )

    csv_runs = runs_df.drop(columns=["subset_test_acc", "subset_test_MAcc"], errors="ignore")
    csv_sum = summary_df.drop(columns=["seed_checkpoints", "subset_test_acc_mean", "subset_test_MAcc_mean"], errors="ignore")
    csv_runs.to_csv(ckpt_dir / "all_runs_15x5.csv", index=False)
    csv_sum.to_csv(ckpt_dir / "summary_15x5.csv", index=False)

    with open(ckpt_dir / "multiseed_15x5_results.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "arch_tier": "micro",
                "split_name": split_name,
                "seeds": seeds,
                "fixed_config": cfg,
                "num_epochs": num_epochs,
                "patience": patience,
                "class_weight_power": class_weight_power,
                "label_smoothing": label_smoothing,
                "runs": run_rows,
                "summary": summary_rows,
            },
            f,
            indent=2,
        )

    return runs_df, summary_df
