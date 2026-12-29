"""DBSCAN clustering with k-distance based parameter selection."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

from src.config import Config
from src.validation.internal import dbscan_three_numbers


def k_distance_curve(matrix: np.ndarray, min_samples: int) -> np.ndarray:
    """Sorted distance to the m-th nearest neighbour, for every point."""
    neighbours = NearestNeighbors(n_neighbors=min_samples).fit(matrix)
    distances, _ = neighbours.kneighbors(matrix)
    return np.sort(distances[:, -1])


def find_knee(curve: np.ndarray) -> float:
    """Locate the knee of a k-distance curve."""
    try:
        from kneed import KneeLocator
        locator = KneeLocator(np.arange(len(curve)), curve, curve="convex",
                              direction="increasing")
        if locator.knee is not None:
            return float(curve[int(locator.knee)])
    except ImportError:
        pass
    return float(np.percentile(curve, 95))


def distance_concentration_ratio(matrix: np.ndarray, sample_n: int = 500,
                                 seed: int = 42) -> dict[str, float]:
    """Quantify how concentrated pairwise distances are in this space."""
    rng = np.random.default_rng(seed)
    n = len(matrix)
    selected = rng.choice(n, size=min(sample_n, n), replace=False)
    sample = matrix[selected]
    distances = np.linalg.norm(sample[:, None, :] - sample[None, :, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    nearest = distances.min(axis=1)
    finite = np.where(np.isinf(distances), -np.inf, distances)
    farthest = finite.max(axis=1)
    return {
        "mean_farthest_over_nearest": round(float(np.mean(farthest / nearest)), 4),
        "median_nearest": round(float(np.median(nearest)), 4),
        "median_farthest": round(float(np.median(farthest)), 4),
        "relative_contrast": round(float(np.mean((farthest - nearest) / nearest)), 4),
        "n_dimensions": int(matrix.shape[1]),
        "n_sampled": int(len(selected)),
    }


def dbscan_grid(
    matrix: np.ndarray, common_space: np.ndarray, config: Config, space_name: str,
) -> tuple[pd.DataFrame, dict[int, np.ndarray], dict[int, float]]:
    """Run the full eps x min_samples grid in one space."""
    settings = config.section("clustering")["dbscan"]
    low, high = settings["eps_scale_range"]
    rows: list[dict[str, Any]] = []
    curves: dict[int, np.ndarray] = {}
    knees: dict[int, float] = {}

    for min_samples in settings["min_samples_grid"]:
        curve = k_distance_curve(matrix, min_samples)
        knee = find_knee(curve)
        curves[min_samples] = curve
        knees[min_samples] = knee

        for eps in np.linspace(low * knee, high * knee, settings["eps_grid_steps"]):
            start = time.perf_counter()
            labels = DBSCAN(eps=float(eps), min_samples=min_samples).fit_predict(matrix)
            numbers = dbscan_three_numbers(common_space, labels)
            assigned = labels[labels >= 0]
            _, counts = np.unique(assigned, return_counts=True) if len(assigned) else (None, np.array([0]))
            rows.append({
                "space": space_name,
                "min_samples": min_samples,
                "eps": round(float(eps), 5),
                "eps_over_knee": round(float(eps / knee), 3) if knee else np.nan,
                "knee": round(knee, 5),
                "largest_cluster_pct": round(100.0 * float(counts.max()) / len(labels), 2),
                "noise_fraction": numbers["noise_pct"] / 100.0,
                "runtime_s": round(time.perf_counter() - start, 3),
                **numbers,
            })
        print(f"    {space_name}: min_samples={min_samples} done (knee={knee:.4f})", flush=True)

    return pd.DataFrame(rows), curves, knees


def select_configuration(grid: pd.DataFrame, config: Config) -> dict[str, Any] | None:
    """Choose the best usable DBSCAN configuration, or report that none exists."""
    ceiling = config.section("clustering")["dbscan"]["max_noise_fraction"]
    usable = grid[
        (grid["n_clusters"] >= 2)
        & (grid["noise_fraction"] <= ceiling)
        & (grid["largest_cluster_pct"] < 95.0)
    ]
    if usable.empty:
        return None
    best = usable.sort_values("silhouette_noise_as_cluster", ascending=False).iloc[0]
    return best.to_dict()


def failure_summary(grid: pd.DataFrame, config: Config) -> dict[str, Any]:
    """Describe *how* the grid failed, when it does."""
    ceiling = config.section("clustering")["dbscan"]["max_noise_fraction"]
    return {
        "n_configurations": int(len(grid)),
        "n_single_cluster": int((grid["n_clusters"] <= 1).sum()),
        "n_above_noise_ceiling": int((grid["noise_fraction"] > ceiling).sum()),
        "n_giant_cluster": int((grid["largest_cluster_pct"] >= 95.0).sum()),
        "n_usable": int(((grid["n_clusters"] >= 2)
                         & (grid["noise_fraction"] <= ceiling)
                         & (grid["largest_cluster_pct"] < 95.0)).sum()),
        "min_noise_fraction_seen": round(float(grid["noise_fraction"].min()), 4),
        "max_clusters_seen": int(grid["n_clusters"].max()),
        "noise_ceiling": ceiling,
    }
