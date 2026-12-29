"""Stage 11.1: per-cluster statistics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import Config
from src.viz.style import slot_to_clock


def cluster_profile_stats(
    labels: np.ndarray,
    r1: pd.DataFrame,
    raw_profiles: pd.DataFrame,
    scalars: pd.DataFrame,
    metadata: pd.DataFrame,
    config: Config,
    jaccard: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Assemble the full per-cluster profiling table.

    Parameters
    ----------
    r1:
        Normalised profiles, for the shape statistics.
    raw_profiles:
        Unnormalised mean profiles in kWh, so magnitude can be reported
        alongside shape. This is the Section 3.2 resolution in practice: the
        clustering runs on shape, but magnitude is retained and reported here.
    jaccard:
        Stage 10 bootstrap stability, joined so that every archetype carries its
        own stability verdict. A cluster below the 0.60 band must not be
        presented as a distinct archetype, and the table is where that is visible.
    """
    from src.validation.internal import peak_hour_spread

    labels = np.asarray(labels)
    valid_groups = config.section("external_validation")["acorn_valid_groups"]
    normalised = r1.to_numpy(dtype=np.float64)
    raw = raw_profiles.reindex(r1.index).to_numpy(dtype=np.float64)
    aligned_scalars = scalars.reindex(r1.index)
    aligned_metadata = metadata.reindex(r1.index)

    spread = peak_hour_spread(normalised, labels).set_index("cluster")

    acorn_base = (
        aligned_metadata.loc[aligned_metadata["Acorn_grouped"].isin(valid_groups),
                             "Acorn_grouped"].value_counts(normalize=True)
    )
    tariff_base = aligned_metadata["stdorToU"].value_counts(normalize=True)

    rows: list[dict[str, Any]] = []
    for cluster in sorted(u for u in np.unique(labels) if u >= 0):
        mask = labels == cluster
        n = int(mask.sum())
        centroid = normalised[mask].mean(axis=0)
        raw_centroid = raw[mask].mean(axis=0)
        peak_slot = int(np.argmax(centroid))
        subset_scalars = aligned_scalars[mask]

        row: dict[str, Any] = {
            "cluster": int(cluster),
            "n_households": n,
            "pct_of_sample": round(100.0 * n / len(labels), 2),
            "peak_halfhour": peak_slot,
            "peak_clock": slot_to_clock(peak_slot),
            "peak_spread_circular_sd_slots": float(spread.loc[cluster, "circular_sd_slots"]),
            "mean_daily_kwh": round(float(raw[mask].sum(axis=1).mean()), 3),
            "mean_daily_kwh_q25": round(float(np.percentile(raw[mask].sum(axis=1), 25)), 3),
            "mean_daily_kwh_q75": round(float(np.percentile(raw[mask].sum(axis=1), 75)), 3),
            "raw_peak_kwh": round(float(raw_centroid.max()), 4),
        }
        for feature in ("night_share", "morning_share", "daytime_share", "evening_share",
                        "daily_cv", "load_factor", "base_load_share", "profile_entropy",
                        "weekday_weekend_ratio", "winter_summer_ratio",
                        "thermal_slope", "thermal_r2", "holiday_ratio"):
            if feature in subset_scalars.columns:
                row[feature] = round(float(subset_scalars[feature].median()), 4)

        # ACORN and tariff composition with lift, restricted to classified households.
        acorn = aligned_metadata.loc[mask, "Acorn_grouped"]
        acorn = acorn[acorn.isin(valid_groups)]
        if len(acorn):
            shares = acorn.value_counts(normalize=True)
            for group in valid_groups:
                share = float(shares.get(group, 0.0))
                row[f"pct_{group}"] = round(100 * share, 2)
                base = float(acorn_base.get(group, np.nan))
                row[f"lift_{group}"] = round(share / base, 3) if base else np.nan

        tariff = aligned_metadata.loc[mask, "stdorToU"].dropna()
        if len(tariff):
            shares = tariff.value_counts(normalize=True)
            for value in tariff_base.index:
                share = float(shares.get(value, 0.0))
                row[f"pct_{value}"] = round(100 * share, 2)
                row[f"lift_{value}"] = round(share / float(tariff_base[value]), 3)

        if jaccard is not None and cluster in jaccard.index:
            row["mean_jaccard"] = float(jaccard.loc[cluster, "mean_jaccard"])
            row["stability_verdict"] = str(jaccard.loc[cluster, "verdict"])

        rows.append(row)

    return pd.DataFrame(rows).set_index("cluster")


def cluster_centroids_and_bands(
    labels: np.ndarray, matrix: pd.DataFrame,
) -> dict[int, dict[str, np.ndarray]]:
    """Mean profile and interquartile band per cluster, for the archetype cards."""
    labels = np.asarray(labels)
    values = matrix.to_numpy(dtype=np.float64)
    result: dict[int, dict[str, np.ndarray]] = {}
    for cluster in sorted(u for u in np.unique(labels) if u >= 0):
        members = values[labels == cluster]
        result[int(cluster)] = {
            "mean": members.mean(axis=0),
            "median": np.median(members, axis=0),
            "q25": np.percentile(members, 25, axis=0),
            "q75": np.percentile(members, 75, axis=0),
            "n": len(members),
        }
    return result


def within_cluster_correlation(
    labels: np.ndarray, profiles: np.ndarray, max_pairs: int = 5000, seed: int = 42,
) -> pd.DataFrame:
    """Centroid-to-member correlation per cluster, following reference [3]."""
    labels = np.asarray(labels)
    rows: list[dict[str, Any]] = []

    for cluster in sorted(u for u in np.unique(labels) if u >= 0):
        members = profiles[labels == cluster]
        n = len(members)
        if n < 2:
            rows.append({"cluster": int(cluster), "n": n, "mean_centroid_r": np.nan})
            continue
        centroid = members.mean(axis=0)
        if np.std(centroid) == 0:
            rows.append({"cluster": int(cluster), "n": n, "mean_centroid_r": np.nan})
            continue
        # Vectorised Pearson correlation of every member against the centroid.
        member_dev = members - members.mean(axis=1, keepdims=True)
        centroid_dev = centroid - centroid.mean()
        numerator = member_dev @ centroid_dev
        denominator = (np.linalg.norm(member_dev, axis=1) * np.linalg.norm(centroid_dev))
        with np.errstate(invalid="ignore", divide="ignore"):
            correlations = np.where(denominator > 0, numerator / denominator, np.nan)
        rows.append({
            "cluster": int(cluster), "n": n,
            "mean_centroid_r": round(float(np.nanmean(correlations)), 5),
        })
    return pd.DataFrame(rows).set_index("cluster")
