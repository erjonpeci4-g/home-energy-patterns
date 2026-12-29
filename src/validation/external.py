"""Stage 9: external validation against ACORN and tariff."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    adjusted_mutual_info_score, adjusted_rand_score, completeness_score,
    homogeneity_score, normalized_mutual_info_score, v_measure_score,
)

from src.config import Config


def correspondence_metrics(labels: np.ndarray, groups: np.ndarray) -> dict[str, float]:
    """ARI, NMI, AMI, homogeneity, completeness and V-measure in one call."""
    return {
        "ari": float(adjusted_rand_score(groups, labels)),
        "nmi": float(normalized_mutual_info_score(groups, labels)),
        "ami": float(adjusted_mutual_info_score(groups, labels)),
        "homogeneity": float(homogeneity_score(groups, labels)),
        "completeness": float(completeness_score(groups, labels)),
        "v_measure": float(v_measure_score(groups, labels)),
        "n": int(len(labels)),
        "n_clusters": int(len(np.unique(labels))),
        "n_groups": int(len(np.unique(groups))),
    }


def contingency(labels: np.ndarray, groups: np.ndarray) -> pd.DataFrame:
    """Cluster x group counts, clusters as rows."""
    return pd.crosstab(pd.Series(labels, name="cluster"), pd.Series(groups, name="group"))


def chi_square_and_cramers_v(table: pd.DataFrame) -> dict[str, float]:
    """Chi-square test of independence, with Cramer's V as the effect size."""
    chi2, p_value, dof, expected = stats.chi2_contingency(table.to_numpy())
    n = table.to_numpy().sum()
    min_dim = min(table.shape) - 1
    cramers_v = float(np.sqrt(chi2 / (n * min_dim))) if n and min_dim else float("nan")
    return {
        "chi2": float(chi2),
        "p_value": float(p_value),
        "dof": int(dof),
        "cramers_v": cramers_v,
        "n": int(n),
        "min_expected_count": float(expected.min()),
    }


def lift_table(table: pd.DataFrame) -> pd.DataFrame:
    """Observed proportion divided by base rate, per cluster and group."""
    base_rate = table.sum(axis=0) / table.to_numpy().sum()
    composition = table.div(table.sum(axis=1), axis=0)
    lift = composition.div(base_rate, axis=1)
    lift.columns = [f"lift_{c}" for c in lift.columns]
    composition.columns = [f"pct_{c}" for c in composition.columns]
    result = pd.concat([table.add_prefix("n_"), (100 * composition).round(2), lift.round(3)], axis=1)
    result.insert(0, "cluster_n", table.sum(axis=1))
    result.insert(1, "cluster_pct", (100 * table.sum(axis=1) / table.to_numpy().sum()).round(2))
    return result


def permutation_null(
    labels: np.ndarray, groups: np.ndarray, config: Config,
    metrics: tuple[str, ...] = ("ari", "nmi", "ami"),
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    """Build the null distribution by shuffling the group labels."""
    settings = config.section("external_validation")
    n_permutations = settings["permutation_n"]
    percentile = settings["permutation_percentile"]
    rng = np.random.default_rng(config["seeds"]["global_seed"])

    observed = correspondence_metrics(labels, groups)
    draws: dict[str, list[float]] = {m: [] for m in metrics}

    shuffled = np.array(groups, copy=True)
    for _ in range(n_permutations):
        rng.shuffle(shuffled)
        values = correspondence_metrics(labels, shuffled)
        for metric in metrics:
            draws[metric].append(values[metric])

    nulls = {m: np.asarray(v) for m, v in draws.items()}
    summary: dict[str, dict[str, float]] = {}
    for metric in metrics:
        null = nulls[metric]
        value = observed[metric]
        # +1 in numerator and denominator: the conventional unbiased estimator,
        # which never reports p = 0 from a finite number of permutations.
        p_value = float((np.sum(null >= value) + 1) / (len(null) + 1))
        summary[metric] = {
            "observed": float(value),
            "null_mean": float(null.mean()),
            "null_sd": float(null.std()),
            f"null_p{percentile}": float(np.percentile(null, percentile)),
            "null_max": float(null.max()),
            "empirical_p": p_value,
            "z_against_null": float((value - null.mean()) / null.std())
            if null.std() > 0 else float("nan"),
            "exceeds_null_p95": bool(value > np.percentile(null, percentile)),
        }
    return nulls, summary


def tariff_within_acorn(
    labels: np.ndarray, tariff: np.ndarray, acorn: np.ndarray,
) -> pd.DataFrame:
    """Test the cluster-tariff association separately within each ACORN group."""
    frame = pd.DataFrame({"cluster": labels, "tariff": tariff, "acorn": acorn})
    rows: list[dict[str, Any]] = []

    pooled = pd.crosstab(frame["cluster"], frame["tariff"])
    rows.append({"stratum": "POOLED (confounded)", "n": int(len(frame)),
                 **chi_square_and_cramers_v(pooled)})

    for group, subset in frame.groupby("acorn"):
        table = pd.crosstab(subset["cluster"], subset["tariff"])
        if table.shape[0] < 2 or table.shape[1] < 2:
            continue
        rows.append({"stratum": str(group), "n": int(len(subset)),
                     **chi_square_and_cramers_v(table)})
    return pd.DataFrame(rows)


def build_external_table(
    labels: np.ndarray,
    metadata: pd.DataFrame,
    config: Config,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Assemble T5.4: every external validation metric against every reference field."""
    valid_groups = config.section("external_validation")["acorn_valid_groups"]
    frame = pd.DataFrame({"label": labels}, index=metadata.index).join(metadata)

    rows: list[dict[str, Any]] = []
    detail: dict[str, Any] = {}

    acorn_mask = frame["Acorn_grouped"].isin(valid_groups)
    n_excluded = int((~acorn_mask).sum())
    detail["n_excluded_acorn"] = n_excluded
    detail["excluded_values"] = (
        frame.loc[~acorn_mask, "Acorn_grouped"].value_counts().to_dict()
    )

    for name, mask, column in (
        ("Acorn_grouped (3 groups)", acorn_mask, "Acorn_grouped"),
        ("Acorn (17 categories)", frame["Acorn"].notna(), "Acorn"),
        ("stdorToU (tariff)", frame["stdorToU"].notna(), "stdorToU"),
    ):
        subset = frame[mask]
        if subset[column].nunique() < 2:
            continue
        metrics = correspondence_metrics(subset["label"].to_numpy(),
                                         subset[column].to_numpy())
        table = contingency(subset["label"].to_numpy(), subset[column].to_numpy())
        chi = chi_square_and_cramers_v(table)
        rows.append({"reference_field": name, **metrics,
                     "chi2": round(chi["chi2"], 2), "chi2_p": chi["p_value"],
                     "cramers_v": round(chi["cramers_v"], 4)})
        detail[name] = {"contingency": table, "lift": lift_table(table), "chi2": chi}

    return pd.DataFrame(rows).round(5), detail
