"""K-Shape clustering - the novelty claim of this dissertation."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from src.config import Config


def fit_kshape(
    series_z: np.ndarray, k: int, config: Config, seed: int | None = None,
) -> tuple[Any, np.ndarray, np.ndarray, dict[str, Any]]:
    """Fit K-Shape on the z-normalised profiles.

    Parameters
    ----------
    series_z:
        (n, 48) z-normalised profiles, R1z. Reshaped internally to tslearn's
        (n, length, 1) univariate convention.

    K-Shape requires z-normalised input: SBD's cross-correlation is only
    scale-invariant under that normalisation, so feeding it min-max data would
    silently change the metric it optimises.

    Returns the model, labels, centroids and sidecar metadata. The centroids are
    in z-normalised amplitude, not kWh, which is why F5.8 labels its axis in
    SD units.
    """
    from tslearn.clustering import KShape

    settings = config.section("clustering")["kshape"]
    seed = seed if seed is not None else config["seeds"]["global_seed"]

    start = time.perf_counter()
    model = KShape(n_clusters=k, n_init=settings["n_init"],
                   max_iter=settings["max_iter"], random_state=seed)
    labels = model.fit_predict(series_z.reshape((series_z.shape[0], series_z.shape[1], 1)))
    runtime = time.perf_counter() - start

    centroids = np.asarray(model.cluster_centers_).reshape(k, -1)
    return model, labels, centroids, {
        "algorithm": "kshape", "k": k, "seed": seed,
        "n_init": settings["n_init"], "max_iter": settings["max_iter"],
        "inertia": float(getattr(model, "inertia_", np.nan)),
        "runtime_s": round(runtime, 3),
        "fitting_space": "R1z",
        "distance": "shape-based distance (SBD)",
    }


def sbd_pair(x: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    """Shape-Based Distance between two series, and the lag that achieves it."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    denominator = np.linalg.norm(x) * np.linalg.norm(y)
    if denominator == 0:
        return 1.0, 0
    correlation = np.correlate(x, y, mode="full") / denominator
    best = int(np.argmax(correlation))
    lag = best - (len(x) - 1)
    return float(1.0 - correlation[best]), lag


def shift_invariance_evidence(
    profiles: np.ndarray, labels_kshape: np.ndarray, labels_kmeans: np.ndarray,
) -> pd.DataFrame:
    """Quantify shift invariance: peak-hour spread tolerated by each algorithm."""
    from src.validation.internal import peak_hour_spread

    kshape = peak_hour_spread(profiles, labels_kshape).assign(algorithm="kshape")
    kmeans = peak_hour_spread(profiles, labels_kmeans).assign(algorithm="kmeans")
    combined = pd.concat([kshape, kmeans], ignore_index=True)

    summary = combined.groupby("algorithm").agg(
        mean_circular_sd_slots=("circular_sd_slots", "mean"),
        median_circular_sd_slots=("circular_sd_slots", "median"),
        max_circular_sd_slots=("circular_sd_slots", "max"),
        mean_distinct_peak_slots=("distinct_peak_slots", "mean"),
    ).round(4)
    combined.attrs["summary"] = summary
    return combined


def find_phase_shifted_pairs(
    series_z: np.ndarray,
    profiles_r1: np.ndarray,
    config: Config,
    n_candidates: int = 3000,
    seed: int | None = None,
) -> pd.DataFrame:
    """Find household pairs that are close under SBD but far under Euclidean."""
    settings = config.section("secondary")["phase_shift"]
    seed = seed if seed is not None else config["seeds"]["global_seed"]
    rng = np.random.default_rng(seed)
    n = len(series_z)

    left = rng.integers(0, n, size=n_candidates)
    right = rng.integers(0, n, size=n_candidates)
    keep = left != right
    left, right = left[keep], right[keep]

    rows: list[dict[str, Any]] = []
    for i, j in zip(left, right):
        sbd, lag = sbd_pair(series_z[i], series_z[j])
        euclidean = float(np.linalg.norm(profiles_r1[i] - profiles_r1[j]))
        rows.append({"i": int(i), "j": int(j), "sbd": sbd, "lag_slots": int(lag),
                     "euclidean": euclidean})

    frame = pd.DataFrame(rows)
    sbd_cut = np.percentile(frame["sbd"], settings["sbd_similar_percentile"])
    euclidean_cut = np.percentile(frame["euclidean"], settings["euclidean_far_percentile"])

    # Strict criterion: similar in shape AND distant in Euclidean space.
    frame["is_phase_shifted"] = (frame["sbd"] <= sbd_cut) & (frame["euclidean"] >= euclidean_cut)

    # The strict criterion can return zero pairs, and on this data it does.
    # That is a finding rather than a failure: it means SBD and Euclidean distance
    # rank household pairs so similarly that the "shape-similar" and
    # "Euclidean-distant" tails do not intersect at all. If daily load profiles
    # were substantially phase-shifted relative to one another, the two metrics
    # would disagree and the intersection would be populated.
    #
    # A rank-gap measure is therefore computed alongside it, so the disagreement
    # between the two metrics can still be quantified and its most extreme cases
    # examined even when no pair satisfies both percentile cuts. A large positive
    # gap means a pair is much closer in shape than in Euclidean terms, which is
    # exactly the phase-shift signature, measured continuously instead of by
    # thresholds that may not both be satisfiable.
    frame["sbd_rank"] = frame["sbd"].rank(pct=True)
    frame["euclidean_rank"] = frame["euclidean"].rank(pct=True)
    frame["rank_gap"] = frame["euclidean_rank"] - frame["sbd_rank"]

    frame.attrs["sbd_cut"] = float(sbd_cut)
    frame.attrs["euclidean_cut"] = float(euclidean_cut)
    frame.attrs["n_candidates"] = int(len(frame))
    frame.attrs["n_strict_phase_shifted"] = int(frame["is_phase_shifted"].sum())
    # Spearman correlation between the two metrics: the headline number for how
    # much shift invariance can possibly buy on this data.
    frame.attrs["spearman_sbd_euclidean"] = float(
        frame["sbd"].corr(frame["euclidean"], method="spearman")
    )
    frame.attrs["pearson_sbd_euclidean"] = float(frame["sbd"].corr(frame["euclidean"]))
    return frame


def assignment_agreement_on_pairs(
    pairs: pd.DataFrame, labels_kshape: np.ndarray, labels_kmeans: np.ndarray,
) -> dict[str, Any]:
    """For phase-shifted pairs, did each algorithm put them together?"""
    strict = pairs[pairs["is_phase_shifted"]]
    used_fallback = strict.empty
    if used_fallback:
        # No pair met both percentile cuts. Fall back to the top decile by rank
        # gap, which is the same signature measured continuously, so the
        # comparison can still be made.
        cutoff = pairs["rank_gap"].quantile(0.90)
        shifted = pairs[pairs["rank_gap"] >= cutoff]
    else:
        shifted = strict

    if shifted.empty:
        return {"n_phase_shifted_pairs": 0, "selection": "none available"}

    kshape_together = (labels_kshape[shifted["i"]] == labels_kshape[shifted["j"]])
    kmeans_together = (labels_kmeans[shifted["i"]] == labels_kmeans[shifted["j"]])
    return {
        "n_phase_shifted_pairs": int(len(shifted)),
        "n_strict_criterion": int(len(strict)),
        "selection": ("top decile by SBD-vs-Euclidean rank gap (strict criterion "
                      "returned no pairs)" if used_fallback
                      else "strict criterion: low SBD and high Euclidean"),
        "spearman_sbd_euclidean": round(pairs.attrs.get("spearman_sbd_euclidean", float("nan")), 4),
        "kshape_co_clustered_pct": round(100.0 * float(kshape_together.mean()), 2),
        "kmeans_co_clustered_pct": round(100.0 * float(kmeans_together.mean()), 2),
        "kshape_only": int((kshape_together & ~kmeans_together).sum()),
        "kmeans_only": int((~kshape_together & kmeans_together).sum()),
        "median_abs_lag_slots": float(shifted["lag_slots"].abs().median()),
        "median_sbd": round(float(shifted["sbd"].median()), 5),
        "median_euclidean": round(float(shifted["euclidean"].median()), 4),
    }
