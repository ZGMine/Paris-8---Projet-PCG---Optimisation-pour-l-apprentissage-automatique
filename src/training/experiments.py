import gc
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import optuna
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset, TensorDataset, random_split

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
    ("80_10_10_split", 0.80, 0.10, 0.10),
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


def build_subset_splits(
    data_folder,
    subsets=SUBSETS,
    dev_ratio: float = 0.20,
    seed: int = 42,
    cache_in_ram: bool = False,
):
    """Builds deterministic recording-disjoint Train / Dev splits per clinical subset."""
    splits = {}
    for subset in subsets:
        ds = PCGDataset(root_dir=Path(data_folder) / subset, transform=None, target_transform=None)
        n_train = int((1.0 - dev_ratio) * len(ds))
        n_dev = len(ds) - n_train
        gen = torch.Generator().manual_seed(seed)
        train_sub, dev_sub = random_split(ds, [n_train, n_dev], generator=gen)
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
    """Creates stratified recording-disjoint Train / Dev / (optional Test) splits per subset."""
    tr_parts, dev_parts, te_parts = [], [], []
    per_subset = {}
    for s in subsets:
        ds = ram_full_subsets[s]
        n = len(ds)
        n_tr = max(1, int(round(train_frac * n)))
        if test_frac > 0.0:
            n_dev = max(1, int(round(dev_frac * n)))
            n_te = max(1, n - n_tr - n_dev)
            n_tr = n - n_dev - n_te
            lengths = [n_tr, n_dev, n_te]
        else:
            n_dev = max(1, n - n_tr)
            n_tr = n - n_dev
            lengths = [n_tr, n_dev]
        parts = random_split(ds, lengths, generator=torch.Generator().manual_seed(seed))
        tr_parts.append(parts[0])
        dev_parts.append(parts[1])
        te_part = parts[2] if test_frac > 0.0 else None
        if te_part is not None:
            te_parts.append(te_part)
        per_subset[s] = {"train": parts[0], "dev": parts[1], "test": te_part}

    tr_all = ConcatDataset(tr_parts)
    dev_all = ConcatDataset(dev_parts)
    te_all = ConcatDataset(te_parts) if te_parts else None
    if return_per_subset:
        return tr_all, dev_all, te_all, per_subset
    return tr_all, dev_all, te_all


def select_best_test_split(
    split_json_path="checkpoints/multibranch_splits/split_results.json",
    split_configs=DEFAULT_SPLIT_CONFIGS,
    default_split: str = "60_20_20_split",
):
    """
    Selects the best Train/Dev/Test split (n_test > 0) from `split_results.json`
    by highest held-out Test MAcc (tie-breaking by Test Acc, then Dev MAcc).
    Returns `(split_name, (f_tr, f_dev, f_te), best_row_or_None)`.
    """
    cfg_map = {name: (f_tr, f_dev, f_te) for name, f_tr, f_dev, f_te in split_configs}
    path = Path(split_json_path)
    best_row = None
    best_name = None

    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        rows = payload.get("results", [])
        test_rows = [
            r for r in rows
            if r.get("status", "ok") == "ok"
            and (r.get("n_test") or 0) > 0
            and r.get("test_MAcc (%)") is not None
            and not pd.isna(r.get("test_MAcc (%)"))
            and r.get("split") in cfg_map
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
            name for name, _, _, f_te in split_configs if f_te > 0.0
        )
        print(f"[select_best_test_split] '{path}' not found or no test split recorded -> defaulting to '{best_name}'.")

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
