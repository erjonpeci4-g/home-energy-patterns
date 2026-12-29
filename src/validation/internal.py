"""Stage 8: internal validation metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    calinski_harabasz_score, davies_bouldin_score, silhouette_samples, silhouette_score,
)

from src.config import Config

# Returned when a metric is undefined, which happens when a labelling has fewer
# than two clusters. NaN rather than 0.0: zero is a legitimate silhouette value
# meaning "on the boundary", and conflating the two would misreport a degenerate
# solution as a merely poor one.
UNDEFINED: float = float("nan")


def _has_enough_clusters(labels: np.ndarray) -> bool:
    """Internal metrics need at least two clusters and at least one point each."""
    unique = np.unique(labels)
    return len(unique) >= 2


def internal_metrics(
    space: np.ndarray, labels: np.ndarray, sample_size: int | None = None,
    random_state: int = 42,
) -> dict[str, float]:
    """Silhouette, Davies-Bouldin and Calinski-Harabasz in one common space.

    Parameters
    ----------
    space:
        The common evaluation space, R1. Not the fitting space.
    sample_size:
        Optionally subsample for the silhouette, which is O(n^2) in distance
        computations. At n=5,526 the full computation takes a few seconds, so this
        is left at None for reported results and used only for the bootstrap
        inner loop in Stage 10.

    Formulae
    --------
    Silhouette (Rousseeuw): ``s(i) = (b(i) - a(i)) / max(a(i), b(i))`` where a(i)
    is the mean distance to points in i's own cluster and b(i) the lowest mean
    distance to any other cluster. Range [-1, 1], higher is better.

    Davies-Bouldin: mean over clusters of the worst-case ratio of within-cluster
    scatter to between-centroid separation. Lower is better, floor 0.

    Calinski-Harabasz: ``(between-cluster dispersion / (k-1)) /
    (within-cluster dispersion / (n-k))``. Higher is better.
    """
    labels = np.asarray(labels)
    if not _has_enough_clusters(labels):
        return {"silhouette": UNDEFINED, "davies_bouldin": UNDEFINED,
                "calinski_harabasz": UNDEFINED, "n_clusters": int(len(np.unique(labels)))}
    return {
        "silhouette": float(silhouette_score(
            space, labels, metric="euclidean",
            sample_size=sample_size, random_state=random_state)),
        "davies_bouldin": float(davies_bouldin_score(space, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(space, labels)),
        "n_clusters": int(len(np.unique(labels))),
    }


def dbscan_three_numbers(space: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """The three numbers every DBSCAN result must be reported with (Section 3.3).

    Returns
    -------
    dict with
        ``silhouette_excluding_noise``
            Computed on non-noise points only. This is the number that looks good
            and is the one usually quoted in the literature. It is inflated: the
            points DBSCAN could not confidently assign have been removed from the
            evaluation, so the remaining points are by construction the easy ones.
        ``coverage_pct``
            Percentage of households actually assigned to a cluster. A silhouette
            of 0.6 at 25% coverage describes a quarter of the sample, not the data.
        ``silhouette_noise_as_cluster``
            Computed with noise treated as its own cluster, so every household is
            evaluated. Usually much lower.
    """
    labels = np.asarray(labels)
    is_noise = labels == -1
    n_total = len(labels)
    n_noise = int(is_noise.sum())
    coverage = 100.0 * (n_total - n_noise) / n_total if n_total else 0.0

    result: dict[str, float] = {
        "n_noise": n_noise,
        "noise_pct": round(100.0 * n_noise / n_total, 3) if n_total else UNDEFINED,
        "coverage_pct": round(coverage, 3),
        "n_clusters": int(len(set(labels[~is_noise]))),
    }

    clean_labels = labels[~is_noise]
    if len(clean_labels) > 1 and len(np.unique(clean_labels)) >= 2:
        result["silhouette_excluding_noise"] = float(
            silhouette_score(space[~is_noise], clean_labels, metric="euclidean")
        )
    else:
        result["silhouette_excluding_noise"] = UNDEFINED

    if _has_enough_clusters(labels):
        result["silhouette_noise_as_cluster"] = float(
            silhouette_score(space, labels, metric="euclidean")
        )
    else:
        result["silhouette_noise_as_cluster"] = UNDEFINED

    return result


def per_sample_silhouette(space: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Per-household silhouette values, for the F5.9 diagrams (reference [12])."""
    return silhouette_samples(space, np.asarray(labels), metric="euclidean")


def cluster_size_balance(labels: np.ndarray) -> dict[str, Any]:
    """Cluster size distribution and its balance."""
    labels = np.asarray(labels)
    assigned = labels[labels >= 0]
    if len(assigned) == 0:
        return {"largest_cluster_pct": UNDEFINED, "size_entropy_normalised": UNDEFINED}
    _, counts = np.unique(assigned, return_counts=True)
    shares = counts / counts.sum()
    entropy = -np.sum(shares * np.log(shares))
    max_entropy = np.log(len(counts)) if len(counts) > 1 else 1.0
    return {
        "n_clusters": int(len(counts)),
        "largest_cluster_n": int(counts.max()),
        "largest_cluster_pct": round(100.0 * float(shares.max()), 2),
        "smallest_cluster_n": int(counts.min()),
        "smallest_cluster_pct": round(100.0 * float(shares.min()), 2),
        "size_ratio_largest_smallest": round(float(counts.max() / counts.min()), 2),
        "size_entropy_normalised": round(float(entropy / max_entropy), 4),
    }


# ---------------------------------------------------------------------------
# Native-space evaluation (appendix table, Stage 8.2)
# ---------------------------------------------------------------------------

def shape_based_distance_matrix(series: np.ndarray) -> np.ndarray:
    """Pairwise Shape-Based Distance, the metric K-Shape optimises."""
    x = np.asarray(series, dtype=np.float64)
    n_series, length = x.shape

    norms = np.linalg.norm(x, axis=1)
    norms[norms == 0] = 1.0

    fft_length = int(2 ** np.ceil(np.log2(2 * length - 1)))
    spectra = np.fft.rfft(x, n=fft_length, axis=1)

    distances = np.zeros((n_series, n_series), dtype=np.float32)
    for i in range(n_series):
        # Cross-correlation of series i against all others in one transform.
        correlation = np.fft.irfft(spectra[i].conj() * spectra, n=fft_length, axis=1)
        # Reassemble the lags into [-(length-1), length-1] order.
        arranged = np.hstack([correlation[:, -(length - 1):], correlation[:, :length]])
        best = arranged.max(axis=1) / (norms[i] * norms)
        distances[i] = (1.0 - best).astype(np.float32)

    np.fill_diagonal(distances, 0.0)
    # Symmetrise: FFT round-off can leave the matrix very slightly asymmetric,
    # and silhouette_score with metric="precomputed" requires exact symmetry.
    return np.clip((distances + distances.T) / 2.0, 0.0, None)


def native_space_metrics(
    series_z: np.ndarray, labels: np.ndarray, config: Config | None = None,  # noqa: F821
    subsample_n: int | None = None, random_state: int = 42,
) -> dict[str, float]:
    """Silhouette under Shape-Based Distance, K-Shape's own metric."""
    labels = np.asarray(labels)
    n = len(series_z)
    rng = np.random.default_rng(random_state)
    if subsample_n is not None and subsample_n < n:
        selected = rng.choice(n, size=subsample_n, replace=False)
    else:
        selected = np.arange(n)

    subset_labels = labels[selected]
    if not _has_enough_clusters(subset_labels):
        return {"silhouette_sbd": UNDEFINED, "n_evaluated": int(len(selected))}

    distances = shape_based_distance_matrix(series_z[selected])
    return {
        "silhouette_sbd": float(silhouette_score(
            distances.astype(np.float64), subset_labels, metric="precomputed")),
        "n_evaluated": int(len(selected)),
    }


def peak_hour_spread(profiles: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    """Circular standard deviation of member peak half-hours, per cluster."""
    labels = np.asarray(labels)
    peaks = np.argmax(profiles, axis=1)
    angles = 2 * np.pi * peaks / profiles.shape[1]

    rows: list[dict[str, Any]] = []
    for cluster in sorted(u for u in np.unique(labels) if u >= 0):
        member_angles = angles[labels == cluster]
        resultant = np.hypot(np.mean(np.cos(member_angles)), np.mean(np.sin(member_angles)))
        resultant = min(max(resultant, 1e-12), 1.0)
        circular_sd_rad = np.sqrt(-2.0 * np.log(resultant))
        mean_angle = np.arctan2(np.mean(np.sin(member_angles)), np.mean(np.cos(member_angles)))
        mean_slot = (mean_angle % (2 * np.pi)) * profiles.shape[1] / (2 * np.pi)
        rows.append({
            "cluster": int(cluster),
            "n": int((labels == cluster).sum()),
            "mean_peak_slot": round(float(mean_slot), 2),
            "circular_sd_slots": round(float(circular_sd_rad * profiles.shape[1] / (2 * np.pi)), 3),
            "resultant_length": round(float(resultant), 4),
            "distinct_peak_slots": int(len(np.unique(peaks[labels == cluster]))),
        })
    return pd.DataFrame(rows)
