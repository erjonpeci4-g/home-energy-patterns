"""Stage 5 and Stage 6: PCA, k-sweeps, elbow and knee detection."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA

from src.config import Config
from src.validation.internal import internal_metrics


# ===========================================================================
# Stage 5 - PCA
# ===========================================================================

def fit_pca(matrix: pd.DataFrame, config: Config) -> tuple[PCA, np.ndarray, np.ndarray]:
    """Fit PCA on a feature matrix."""
    pca = PCA(random_state=config["seeds"]["global_seed"])
    scores = pca.fit_transform(matrix.to_numpy(dtype=np.float64))
    return pca, scores, pca.explained_variance_ratio_


def components_for_variance(explained: np.ndarray, targets: list[float]) -> dict[str, int]:
    """Number of components needed to reach each cumulative variance target."""
    cumulative = np.cumsum(explained)
    return {f"{t:.0%}": int(np.searchsorted(cumulative, t) + 1) for t in targets}


def build_pca_matrix(
    matrix: pd.DataFrame, config: Config
) -> tuple[pd.DataFrame, PCA, np.ndarray]:
    """Build ``R1_pca``, retaining the configured variance target."""
    target = config.section("representations")["pca_variance_target"]
    pca, scores, explained = fit_pca(matrix, config)
    n_components = int(np.searchsorted(np.cumsum(explained), target) + 1)
    reduced = pd.DataFrame(
        scores[:, :n_components],
        index=matrix.index,
        columns=[f"pc{i + 1}" for i in range(n_components)],
    )
    return reduced, pca, explained


# ===========================================================================
# Stage 6 - k sweeps
# ===========================================================================

def kmeans_sweep(
    matrix: np.ndarray,
    common_space: np.ndarray,
    config: Config,
    seeds: list[int] | None = None,
) -> pd.DataFrame:
    """Sweep k for K-means across several seeds."""
    selection = config.section("selection")
    seeds = seeds or config["seeds"]["sweep_seeds"]
    rows: list[dict[str, Any]] = []

    for k in range(selection["k_min"], selection["k_max"] + 1):
        for seed in seeds:
            start = time.perf_counter()
            model = KMeans(n_clusters=k, n_init=selection["kmeans_n_init_sweep"],
                           random_state=seed)
            labels = model.fit_predict(matrix)
            rows.append({
                "algorithm": "kmeans", "k": k, "seed": seed,
                "inertia": float(model.inertia_),
                **internal_metrics(common_space, labels),
                "runtime_s": round(time.perf_counter() - start, 3),
            })
        print(f"    k={k} done", flush=True)
    return pd.DataFrame(rows)


def stratified_subsample(
    n: int, size: int, strata: np.ndarray | None, seed: int
) -> np.ndarray:
    """Draw a subsample, preserving stratum proportions when strata are supplied."""
    generator = np.random.default_rng(seed)
    if size >= n:
        return np.arange(n)
    if strata is None:
        return np.sort(generator.choice(n, size=size, replace=False))

    selected: list[np.ndarray] = []
    for value in np.unique(strata):
        members = np.flatnonzero(strata == value)
        take = max(1, int(round(size * len(members) / n)))
        take = min(take, len(members))
        selected.append(generator.choice(members, size=take, replace=False))
    return np.sort(np.concatenate(selected))


def kshape_sweep(
    matrix_z: np.ndarray,
    common_space: np.ndarray,
    config: Config,
    seed: int | None = None,
    subsample_index: np.ndarray | None = None,
) -> pd.DataFrame:
    """Sweep k for K-Shape on R1z, evaluated in the common space R1.

    Parameters
    ----------
    subsample_index:
        Row indices to sweep over. Both the fitting matrix and the evaluation
        space are restricted to these rows, so the metrics remain internally
        consistent.

    Cost note. The full sweep parameters (``n_init=10``, ``max_iter=100``,
    full sample) were measured at ~512 s for k=2 alone, extrapolating to about
    8.5 hours across k=2..15 since cost scales with k. The sweep is therefore run
    with reduced restarts and iterations on a stratified subsample (all three
    values are in config). The final K-Shape fit in Stage 7.4 uses the full
    parameters on the whole sample.
    """
    from tslearn.clustering import KShape

    selection = config.section("selection")
    seed = seed if seed is not None else config["seeds"]["global_seed"]

    if subsample_index is not None:
        matrix_z = matrix_z[subsample_index]
        common_space = common_space[subsample_index]

    series = matrix_z.reshape((matrix_z.shape[0], matrix_z.shape[1], 1))
    rows: list[dict[str, Any]] = []

    for k in range(selection["k_min"], selection["k_max"] + 1):
        start = time.perf_counter()
        model = KShape(n_clusters=k, n_init=selection["kshape_n_init_sweep"],
                       max_iter=selection["kshape_max_iter"], random_state=seed)
        labels = model.fit_predict(series)
        rows.append({
            "algorithm": "kshape", "k": k, "seed": seed,
            "inertia": float(getattr(model, "inertia_", np.nan)),
            **internal_metrics(common_space, labels),
            "runtime_s": round(time.perf_counter() - start, 3),
            "n_evaluated": int(len(series)),
        })
        print(f"    k={k} done in {rows[-1]['runtime_s']:.1f}s "
              f"(silhouette {rows[-1]['silhouette']:.4f})", flush=True)
    return pd.DataFrame(rows)


def ward_linkage(matrix: np.ndarray, config: Config) -> np.ndarray:
    """Ward linkage matrix on the full sample."""
    from scipy.cluster.hierarchy import linkage

    return linkage(matrix, method=config.section("clustering")["ward"]["linkage_method"])


def ward_sweep(
    linkage_matrix: np.ndarray, common_space: np.ndarray, config: Config
) -> pd.DataFrame:
    """Metrics at every dendrogram cut from k_min to k_max."""
    from scipy.cluster.hierarchy import fcluster

    selection = config.section("selection")
    rows: list[dict[str, Any]] = []
    for k in range(selection["k_min"], selection["k_max"] + 1):
        labels = fcluster(linkage_matrix, t=k, criterion="maxclust") - 1
        rows.append({
            "algorithm": "ward", "k": k, "seed": 0,
            "inertia": np.nan,
            **internal_metrics(common_space, labels),
            "runtime_s": np.nan,
        })
    return pd.DataFrame(rows)


def merge_distances(linkage_matrix: np.ndarray) -> np.ndarray:
    """The merge heights, ascending. ``[-i]`` is the height that forms i+1 clusters."""
    return linkage_matrix[:, 2]


def dendrogram_gap_k(linkage_matrix: np.ndarray, k_max: int) -> int:
    """The k implied by the largest relative jump in merge distance."""
    heights = linkage_matrix[:, 2]
    # heights[-i] forms i+1 clusters, so walk the top of the tree.
    top = heights[-(k_max + 1):][::-1]
    gaps = np.diff(top)
    if len(gaps) == 0:
        return 2
    # gaps[i] is the drop from the (i+2)-cluster height to the (i+3)-cluster one.
    return int(np.argmin(gaps)) + 2


def detect_knee(ks: np.ndarray, values: np.ndarray, curve: str = "convex",
                direction: str = "decreasing") -> int | None:
    """Locate the elbow programmatically with ``kneed``."""
    try:
        from kneed import KneeLocator
    except ImportError:
        return None
    locator = KneeLocator(ks, values, curve=curve, direction=direction)
    return int(locator.knee) if locator.knee is not None else None


def convergence_table(sweep: pd.DataFrame, config: Config,
                      extra: dict[str, Any] | None = None) -> pd.DataFrame:
    """Stage 6.6 - the k suggested by each criterion, side by side."""
    rows: list[dict[str, Any]] = []
    for algorithm, subset in sweep.groupby("algorithm"):
        grouped = subset.groupby("k")
        means = grouped.mean(numeric_only=True)
        rows.append({
            "algorithm": algorithm,
            "k_by_silhouette_max": int(means["silhouette"].idxmax()),
            "silhouette_at_best": round(float(means["silhouette"].max()), 4),
            "k_by_davies_bouldin_min": int(means["davies_bouldin"].idxmin()),
            "k_by_calinski_harabasz_max": int(means["calinski_harabasz"].idxmax()),
            "k_by_elbow": detect_knee(means.index.to_numpy(), means["inertia"].to_numpy())
            if means["inertia"].notna().any() else None,
            "max_silhouette_sd_across_seeds": round(
                float(subset.groupby("k")["silhouette"].std().max()), 4),
        })
    frame = pd.DataFrame(rows)
    frame["k_published_reference1"] = config.section("selection")["reference_published_k"]
    if extra:
        for key, value in extra.items():
            frame[key] = value
    return frame
