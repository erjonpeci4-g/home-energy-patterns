"""Near-neighbour alternatives to K-means."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.cluster import SpectralClustering
from sklearn.metrics import pairwise_distances
from sklearn.mixture import GaussianMixture

from src.config import Config


# ---------------------------------------------------------------------------
# K-medoids (Partitioning Around Medoids)
# ---------------------------------------------------------------------------

def fit_kmedoids(
    matrix: np.ndarray, k: int, config: Config, seed: int | None = None,
    max_iter: int = 300,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Partition around medoids: like K-means, but centres are real households."""
    seed = seed if seed is not None else config["seeds"]["global_seed"]
    rng = np.random.default_rng(seed)
    start = time.perf_counter()

    distances = pairwise_distances(matrix, metric="euclidean")
    n = len(matrix)

    # k-means++ style seeding, on distances rather than coordinates
    medoids = [int(rng.integers(n))]
    for _ in range(1, k):
        nearest = distances[:, medoids].min(axis=1)
        probabilities = nearest ** 2
        total = probabilities.sum()
        if total <= 0:
            medoids.append(int(rng.integers(n)))
            continue
        medoids.append(int(rng.choice(n, p=probabilities / total)))
    medoids = np.array(medoids)

    labels = distances[:, medoids].argmin(axis=1)
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        moved = False
        for cluster in range(k):
            members = np.flatnonzero(labels == cluster)
            if members.size == 0:
                continue
            # the member with the smallest total distance to its fellow members
            within = distances[np.ix_(members, members)].sum(axis=1)
            candidate = members[int(within.argmin())]
            if candidate != medoids[cluster]:
                medoids[cluster] = candidate
                moved = True
        new_labels = distances[:, medoids].argmin(axis=1)
        if not moved and np.array_equal(new_labels, labels):
            labels = new_labels
            break
        labels = new_labels

    runtime = time.perf_counter() - start
    cost = float(distances[np.arange(n), medoids[labels]].sum())

    return labels, matrix[medoids], {
        "algorithm": "kmedoids", "k": k, "seed": seed,
        "n_iter": int(n_iter),
        "total_cost": round(cost, 4),
        "medoid_indices": [int(i) for i in medoids],
        "runtime_s": round(runtime, 3),
        "fitting_space": "R1",
        "relaxes": "mean centre -> medoid, robust to outliers",
    }


# ---------------------------------------------------------------------------
# Fuzzy c-means
# ---------------------------------------------------------------------------

def fit_fuzzy_cmeans(
    matrix: np.ndarray, k: int, config: Config, seed: int | None = None,
    m: float = 2.0, max_iter: int = 300, tol: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Soft clustering: every household gets a degree of membership in every group."""
    seed = seed if seed is not None else config["seeds"]["global_seed"]
    rng = np.random.default_rng(seed)
    start = time.perf_counter()

    n = len(matrix)
    memberships = rng.random((n, k))
    memberships /= memberships.sum(axis=1, keepdims=True)

    centroids = np.zeros((k, matrix.shape[1]))
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        weights = memberships ** m
        centroids = (weights.T @ matrix) / weights.sum(axis=0)[:, None]

        distances = np.linalg.norm(matrix[:, None, :] - centroids[None, :, :], axis=2)
        # a household sitting exactly on a centroid would divide by zero; the
        # floor keeps the update finite and its effect is far below tol
        distances = np.fmax(distances, 1e-12)

        inverse = distances ** (-2.0 / (m - 1.0))
        updated = inverse / inverse.sum(axis=1, keepdims=True)

        shift = float(np.abs(updated - memberships).max())
        memberships = updated
        if shift < tol:
            break

    labels = memberships.argmax(axis=1)
    runtime = time.perf_counter() - start

    top = np.sort(memberships, axis=1)
    max_membership = top[:, -1]
    margin = top[:, -1] - top[:, -2]
    # Normalised partition entropy: 0 when every household is assigned with full
    # confidence, 1 when memberships are uniform across all k clusters.
    safe = np.clip(memberships, 1e-12, None)
    entropy = -(safe * np.log(safe)).sum(axis=1) / np.log(k)

    return labels, centroids, memberships, {
        "algorithm": "fuzzy_cmeans", "k": k, "seed": seed, "fuzzifier_m": m,
        "n_iter": int(n_iter),
        "mean_max_membership": round(float(max_membership.mean()), 4),
        "median_max_membership": round(float(np.median(max_membership)), 4),
        "pct_confident_above_0.7": round(float((max_membership > 0.7).mean() * 100), 2),
        "pct_ambiguous_below_0.5": round(float((max_membership < 0.5).mean() * 100), 2),
        "pct_margin_below_0.2": round(float((margin < 0.2).mean() * 100), 2),
        "mean_normalised_entropy": round(float(entropy.mean()), 4),
        "runtime_s": round(runtime, 3),
        "fitting_space": "R1",
        "relaxes": "hard assignment -> degrees of membership",
    }


def membership_summary(memberships: np.ndarray, labels: np.ndarray) -> "Any":
    """Per-cluster confidence statistics, for the Chapter 6 continuum discussion."""
    import pandas as pd

    k = memberships.shape[1]
    rows = []
    for cluster in range(k):
        members = memberships[labels == cluster]
        if members.size == 0:
            continue
        own = members[:, cluster]
        others = members.copy()
        others[:, cluster] = -np.inf
        runner_up = others.argmax(axis=1)
        counts = np.bincount(runner_up, minlength=k)
        counts[cluster] = 0
        rows.append({
            "cluster": cluster,
            "n_members": int(len(members)),
            "mean_membership_in_own_cluster": round(float(own.mean()), 4),
            "pct_members_above_0.7": round(float((own > 0.7).mean() * 100), 2),
            "pct_members_below_0.5": round(float((own < 0.5).mean() * 100), 2),
            "most_confused_with": int(counts.argmax()),
            "pct_confused_with_that": round(float(counts.max() / len(members) * 100), 2),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Gaussian mixture
# ---------------------------------------------------------------------------

def fit_gaussian_mixture(
    matrix: np.ndarray, k: int, config: Config, seed: int | None = None,
    covariance_type: str = "diag", n_init: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Model each cluster as a Gaussian, so clusters may differ in shape and spread."""
    seed = seed if seed is not None else config["seeds"]["global_seed"]
    start = time.perf_counter()

    model = GaussianMixture(
        n_components=k, covariance_type=covariance_type,
        n_init=n_init, random_state=seed,
    )
    labels = model.fit_predict(matrix)
    posteriors = model.predict_proba(matrix)
    runtime = time.perf_counter() - start

    confidence = posteriors.max(axis=1)

    return labels, np.asarray(model.means_), posteriors, {
        "algorithm": "gmm", "k": k, "seed": seed,
        "covariance_type": covariance_type, "n_init": n_init,
        "converged": bool(model.converged_),
        "n_iter": int(model.n_iter_),
        "bic": round(float(model.bic(matrix)), 2),
        "aic": round(float(model.aic(matrix)), 2),
        "log_likelihood": round(float(model.score(matrix) * len(matrix)), 2),
        "mean_posterior_confidence": round(float(confidence.mean()), 4),
        "pct_confident_above_0.9": round(float((confidence > 0.9).mean() * 100), 2),
        "runtime_s": round(runtime, 3),
        "fitting_space": "R1",
        "relaxes": "spherical equal-variance clusters -> per-cluster covariance",
    }


# ---------------------------------------------------------------------------
# Spectral clustering
# ---------------------------------------------------------------------------

def fit_spectral(
    matrix: np.ndarray, k: int, config: Config, seed: int | None = None,
    n_neighbors: int = 20, subsample: int | None = 2000,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Cluster the similarity graph rather than the coordinate space."""
    seed = seed if seed is not None else config["seeds"]["global_seed"]
    rng = np.random.default_rng(seed)
    start = time.perf_counter()

    n = len(matrix)
    if subsample is not None and subsample < n:
        selected = np.sort(rng.choice(n, size=subsample, replace=False))
    else:
        selected = np.arange(n)

    model = SpectralClustering(
        n_clusters=k, affinity="nearest_neighbors", n_neighbors=n_neighbors,
        assign_labels="kmeans", random_state=seed, n_jobs=-1,
    )
    sub_labels = model.fit_predict(matrix[selected])
    runtime = time.perf_counter() - start

    labels = np.full(n, -1, dtype=int)
    labels[selected] = sub_labels

    centroids = np.vstack([
        matrix[selected][sub_labels == i].mean(axis=0)
        if (sub_labels == i).any() else np.zeros(matrix.shape[1])
        for i in range(k)
    ])

    return labels, centroids, {
        "algorithm": "spectral", "k": k, "seed": seed,
        "affinity": "nearest_neighbors", "n_neighbors": n_neighbors,
        "n_fitted": int(len(selected)),
        "subsampled": bool(len(selected) < n),
        "runtime_s": round(runtime, 3),
        "fitting_space": "R1",
        "relaxes": "convex Euclidean clusters -> graph-based, non-convex",
    }
