"""K-means clustering on R1."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.cluster import KMeans

from src.config import Config


def fit_kmeans(
    matrix: np.ndarray, k: int, config: Config, seed: int | None = None,
    n_init: int | None = None,
) -> tuple[KMeans, np.ndarray, dict[str, Any]]:
    """Fit K-means at a given k."""
    seed = seed if seed is not None else config["seeds"]["global_seed"]
    n_init = n_init if n_init is not None else config.section("clustering")["kmeans"]["n_init"]

    start = time.perf_counter()
    model = KMeans(n_clusters=k, n_init=n_init, random_state=seed)
    labels = model.fit_predict(matrix)
    runtime = time.perf_counter() - start

    return model, labels, {
        "algorithm": "kmeans", "k": k, "seed": seed, "n_init": n_init,
        "inertia": float(model.inertia_),
        "n_iter": int(model.n_iter_),
        "runtime_s": round(runtime, 3),
        "fitting_space": "R1",
    }


def cluster_centroids(model: KMeans) -> np.ndarray:
    """The k x 48 centroid array, directly interpretable as archetype load curves."""
    return np.asarray(model.cluster_centers_)


def assign_to_centroids(matrix: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Nearest-centroid assignment, for the demo app's household lookup."""
    distances = np.linalg.norm(matrix[:, None, :] - centroids[None, :, :], axis=2)
    return distances.argmin(axis=1)


def distances_to_centroids(matrix: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Euclidean distance from each household to every centroid."""
    return np.linalg.norm(matrix[:, None, :] - centroids[None, :, :], axis=2)
