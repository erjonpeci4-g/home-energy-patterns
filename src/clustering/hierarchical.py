"""Hierarchical Agglomerative Clustering, Ward's method."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import fcluster
from sklearn.metrics import adjusted_rand_score

from src.config import Config


def cut_linkage(linkage_matrix: np.ndarray, k: int) -> np.ndarray:
    """Cut the dendrogram into k clusters."""
    return fcluster(linkage_matrix, t=k, criterion="maxclust") - 1


def fit_ward(
    matrix: np.ndarray, k: int, config: Config, linkage_matrix: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Cut the Ward tree at k and compute the cluster mean profiles."""
    from src.clustering.selection import ward_linkage

    start = time.perf_counter()
    if linkage_matrix is None:
        linkage_matrix = ward_linkage(matrix, config)
    labels = cut_linkage(linkage_matrix, k)
    runtime = time.perf_counter() - start

    centroids = np.vstack([matrix[labels == i].mean(axis=0) for i in range(k)])
    return labels, centroids, {
        "algorithm": "ward", "k": k,
        "linkage_method": config.section("clustering")["ward"]["linkage_method"],
        "runtime_s": round(runtime, 3),
        "fitting_space": "R1",
    }


def agreement_with(labels_a: np.ndarray, labels_b: np.ndarray) -> float:
    """Adjusted Rand Index between two labellings of the same households."""
    return float(adjusted_rand_score(labels_a, labels_b))
