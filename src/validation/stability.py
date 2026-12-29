"""Stage 10: stability and robustness."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from src.config import Config


def jaccard(set_a: set[int], set_b: set[int]) -> float:
    """|A and B| / |A or B|. Returns 0.0 for two empty sets rather than raising."""
    union = len(set_a | set_b)
    return len(set_a & set_b) / union if union else 0.0


def bootstrap_stability(
    matrix: np.ndarray,
    reference_labels: np.ndarray,
    fit_function: Callable[[np.ndarray, int], np.ndarray],
    config: Config,
    k: int,
) -> pd.DataFrame:
    """Bootstrap cluster stability by maximum Jaccard similarity."""
    settings = config.section("stability")
    n_bootstrap = settings["bootstrap_n"]
    fraction = settings["bootstrap_fraction"]
    rng = np.random.default_rng(config["seeds"]["global_seed"])

    n = len(matrix)
    sample_size = int(round(fraction * n))
    reference_sets = {
        cluster: set(np.flatnonzero(reference_labels == cluster))
        for cluster in np.unique(reference_labels) if cluster >= 0
    }
    scores: dict[int, list[float]] = {c: [] for c in reference_sets}

    for iteration in range(n_bootstrap):
        selected = rng.choice(n, size=sample_size, replace=False)
        resampled_labels = fit_function(matrix[selected], k)

        resampled_sets = [
            set(selected[resampled_labels == cluster].tolist())
            for cluster in np.unique(resampled_labels) if cluster >= 0
        ]
        for cluster, original in reference_sets.items():
            # Restrict the original cluster to the resampled subset: a member that
            # was not drawn cannot be recovered, and counting it as a miss would
            # penalise the cluster for the sampling rather than for instability.
            original_in_sample = original & set(selected.tolist())
            if not original_in_sample:
                continue
            scores[cluster].append(
                max((jaccard(original_in_sample, candidate) for candidate in resampled_sets),
                    default=0.0)
            )
        if (iteration + 1) % 25 == 0:
            print(f"      bootstrap {iteration + 1}/{n_bootstrap}", flush=True)

    bands = settings["jaccard_bands"]
    rows = []
    for cluster, values in scores.items():
        mean_jaccard = float(np.mean(values)) if values else float("nan")
        rows.append({
            "cluster": int(cluster),
            "n_members": len(reference_sets[cluster]),
            "mean_jaccard": round(mean_jaccard, 4),
            "std_jaccard": round(float(np.std(values)), 4) if values else float("nan"),
            "min_jaccard": round(float(np.min(values)), 4) if values else float("nan"),
            "n_resamples": len(values),
            "verdict": ("stable" if mean_jaccard >= bands["stable"]
                        else "reportable with caveat" if mean_jaccard >= bands["reportable"]
                        else "UNSTABLE - do not present as an archetype"),
        })
    return pd.DataFrame(rows).set_index("cluster").sort_index()


def seed_sensitivity(
    matrix: np.ndarray,
    fit_function: Callable[[np.ndarray, int, int], np.ndarray],
    config: Config,
    k: int,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Pairwise ARI between runs that differ only in random seed."""
    n_seeds = config.section("stability")["stability_seeds_n"] \
        if "stability_seeds_n" in config.section("stability") \
        else config["seeds"]["stability_seeds_n"]
    base_seed = config["seeds"]["global_seed"]
    seeds = [base_seed + i for i in range(n_seeds)]

    label_sets = []
    for seed in seeds:
        label_sets.append(fit_function(matrix, k, seed))

    rows = []
    values = []
    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):
            score = float(adjusted_rand_score(label_sets[i], label_sets[j]))
            rows.append({"seed_a": seeds[i], "seed_b": seeds[j], "ari": round(score, 4)})
            values.append(score)

    summary = {
        "n_seeds": len(seeds),
        "n_pairs": len(values),
        "mean_pairwise_ari": round(float(np.mean(values)), 4),
        "min_pairwise_ari": round(float(np.min(values)), 4),
        "max_pairwise_ari": round(float(np.max(values)), 4),
        "sd_pairwise_ari": round(float(np.std(values)), 4),
        "n_identical_pairs": int(sum(1 for v in values if v > 0.999)),
    }
    return pd.DataFrame(rows), summary


def compare_to_primary(
    primary_labels: np.ndarray, variant_labels: np.ndarray, label: str,
    common_space: np.ndarray | None = None,
) -> dict[str, Any]:
    """One row of the consolidated robustness table."""
    from src.validation.internal import internal_metrics

    row: dict[str, Any] = {
        "perturbation": label,
        "ari_vs_primary": round(float(adjusted_rand_score(primary_labels, variant_labels)), 4),
        "n_clusters": int(len(np.unique(variant_labels[variant_labels >= 0]))),
        "n_households": int(len(variant_labels)),
    }
    if common_space is not None:
        metrics = internal_metrics(common_space, variant_labels)
        row.update({
            "silhouette": round(metrics["silhouette"], 4),
            "davies_bouldin": round(metrics["davies_bouldin"], 4),
            "calinski_harabasz": round(metrics["calinski_harabasz"], 1),
        })
    return row


def align_labels(reference: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Relabel ``other`` so its cluster ids best match ``reference``."""
    from scipy.optimize import linear_sum_assignment

    reference_ids = np.unique(reference)
    other_ids = np.unique(other)
    table = np.zeros((len(other_ids), len(reference_ids)), dtype=int)
    for i, o in enumerate(other_ids):
        for j, r in enumerate(reference_ids):
            table[i, j] = np.sum((other == o) & (reference == r))

    rows, cols = linear_sum_assignment(-table)
    mapping = {int(other_ids[i]): int(reference_ids[j]) for i, j in zip(rows, cols)}
    return np.array([mapping.get(int(v), int(v)) for v in other], dtype=int)


def temporal_persistence(
    labels_first: np.ndarray, labels_second: np.ndarray,
) -> dict[str, Any]:
    """Stage 12.3 - do households stay in their cluster across the two halves?"""
    aligned = align_labels(labels_first, labels_second)
    same = aligned == labels_first
    return {
        "ari_between_halves": round(float(adjusted_rand_score(labels_first, labels_second)), 4),
        "pct_same_cluster_after_alignment": round(100.0 * float(same.mean()), 2),
        "n_households": int(len(labels_first)),
        "n_persistent": int(same.sum()),
    }
