"""
Fonctions utilisées pour l'entraînement des modèles
"""

from .train import BinaryMAccMetric, audio_collate_fn, train_model
from .experiments import (
    DEFAULT_SPLIT_CONFIGS,
    SUBSETS,
    InMemoryAudioSubset,
    benchmark_latency_ms_per_rec,
    build_stratified_train_dev_test,
    build_subset_splits,
    build_weighted_criterion,
    evaluate_model_on_loader,
    fit_stacked_combiner,
    load_full_subsets_in_ram,
    metrics_from_logits,
    precompute_expert_logits,
    run_deterministic_multiseed_15combos,
    run_parallel_multi_split_eval,
    run_parallel_multiseed_top_k,
    run_parallel_optuna_multibranch,
    select_best_test_split,
)

__all__ = [
    "BinaryMAccMetric",
    "DEFAULT_SPLIT_CONFIGS",
    "InMemoryAudioSubset",
    "SUBSETS",
    "audio_collate_fn",
    "benchmark_latency_ms_per_rec",
    "build_stratified_train_dev_test",
    "build_subset_splits",
    "build_weighted_criterion",
    "evaluate_model_on_loader",
    "fit_stacked_combiner",
    "load_full_subsets_in_ram",
    "metrics_from_logits",
    "precompute_expert_logits",
    "run_deterministic_multiseed_15combos",
    "run_parallel_multi_split_eval",
    "run_parallel_multiseed_top_k",
    "run_parallel_optuna_multibranch",
    "select_best_test_split",
    "train_model",
]

__version__ = '0.0.1'
