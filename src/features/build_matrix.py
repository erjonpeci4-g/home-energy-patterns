"""Stage 4.4: assembly of the four feature matrices."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import Config
from src.data import load as dl
from src.features import preprocess as pp
from src.features.engineer import FEATURE_COLUMNS

N_SLOTS = 48


# ---------------------------------------------------------------------------
# Daily aggregates feeding the scalar features
# ---------------------------------------------------------------------------

def compute_daily_stats(
    day_index: pd.DataFrame, households: pd.Index, config: Config
) -> pd.DataFrame:
    """Per-household daily aggregates: means by day type, season and holiday, and CV."""
    prep = config.section("preprocessing")
    frame = day_index[day_index["LCLid"].astype(str).isin(set(households.astype(str)))].copy()
    frame["LCLid"] = frame["LCLid"].astype(str)
    frame["day"] = pd.to_datetime(frame["day"])

    # Reapply the Stage 3 day-level rules so these aggregates cover exactly the
    # same household-days as the profiles do.
    frame = frame[(frame["n_valid"] >= prep["min_valid_halfhours"])
                  & (frame["daily_total"] > 0)
                  & (frame["daily_total"] <= prep["max_daily_kwh"])]

    holidays = set(dl.load_bank_holidays(config))
    frame["is_weekend"] = frame["day"].dt.dayofweek >= 5
    frame["is_holiday"] = frame["day"].dt.normalize().isin(holidays)
    frame["season"] = dl.season_of(frame["day"].dt.month, config)

    grouped = frame.groupby("LCLid", observed=True)["daily_total"]
    stats = pd.DataFrame({
        "mean_daily_kwh": grouped.mean(),
        "std_daily_kwh": grouped.std(),
        "n_days": grouped.size(),
    })
    stats["daily_cv"] = stats["std_daily_kwh"] / stats["mean_daily_kwh"].replace(0, np.nan)

    def mean_where(mask: pd.Series, name: str) -> pd.Series:
        return frame[mask].groupby("LCLid", observed=True)["daily_total"].mean().rename(name)

    stats = stats.join(mean_where(~frame["is_weekend"], "mean_weekday_kwh"))
    stats = stats.join(mean_where(frame["is_weekend"], "mean_weekend_kwh"))
    stats = stats.join(mean_where(frame["is_holiday"], "mean_holiday_kwh"))
    stats = stats.join(mean_where(~frame["is_weekend"] & ~frame["is_holiday"],
                                  "mean_nonholiday_weekday_kwh"))
    for season in config.section("features")["seasons"]:
        stats = stats.join(mean_where(frame["season"] == season, f"mean_{season}_kwh"))

    return stats.reindex(pd.Index(households.astype(str), name="LCLid"))


def daily_totals_long(day_index: pd.DataFrame, households: pd.Index, config: Config) -> pd.DataFrame:
    """Retained household-days in long form, for the thermal regression."""
    prep = config.section("preprocessing")
    frame = day_index[day_index["LCLid"].astype(str).isin(set(households.astype(str)))].copy()
    frame["LCLid"] = frame["LCLid"].astype(str)
    frame["day"] = pd.to_datetime(frame["day"])
    return frame[(frame["n_valid"] >= prep["min_valid_halfhours"])
                 & (frame["daily_total"] > 0)
                 & (frame["daily_total"] <= prep["max_daily_kwh"])][["LCLid", "day", "daily_total"]]


# ---------------------------------------------------------------------------
# The four representations
# ---------------------------------------------------------------------------

def build_r1(mean_profiles: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """R1 - min-max normalised mean profile. The primary representation."""
    values, degenerate = pp.minmax_normalise(mean_profiles.to_numpy())
    return pd.DataFrame(values, index=mean_profiles.index,
                        columns=[f"s{i}" for i in range(N_SLOTS)]), degenerate


def build_r1z(mean_profiles: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """R1z - z-normalised mean profile, required by K-Shape."""
    values, degenerate = pp.znormalise(mean_profiles.to_numpy())
    return pd.DataFrame(values, index=mean_profiles.index,
                        columns=[f"z{i}" for i in range(N_SLOTS)]), degenerate


def build_r2(weekday: pd.DataFrame, weekend: pd.DataFrame) -> pd.DataFrame:
    """R2 - weekday profile concatenated with weekend profile, 96 dimensions."""
    aligned = weekend.reindex(weekday.index)
    combined = np.hstack([weekday.to_numpy(), aligned.to_numpy()])
    # A household missing an entire day type cannot have a meaningful R2 row.
    combined = np.where(np.isnan(combined), np.nan, combined)
    normalised = pp.minmax_normalise_joint(combined, n_parts=2)
    columns = ([f"wd{i}" for i in range(N_SLOTS)] + [f"we{i}" for i in range(N_SLOTS)])
    return pd.DataFrame(normalised, index=weekday.index, columns=columns)


def standardise(frame: pd.DataFrame) -> pd.DataFrame:
    """Z-score each column across households, ignoring NaN."""
    values = frame.to_numpy(dtype=np.float64)
    means = np.nanmean(values, axis=0)
    stds = np.nanstd(values, axis=0)
    stds = np.where((stds == 0) | ~np.isfinite(stds), 1.0, stds)
    return pd.DataFrame((values - means) / stds, index=frame.index, columns=frame.columns)


def winsorise_scalars(frame: pd.DataFrame, config: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clip each scalar column to its own percentile bounds before standardising."""
    low_pct, high_pct = config.section("representations")["scalar_winsorise_percentiles"]
    lower = frame.quantile(low_pct / 100.0)
    upper = frame.quantile(high_pct / 100.0)
    clipped = frame.clip(lower=lower, upper=upper, axis=1)
    report = pd.DataFrame({
        "lower_bound": lower.round(4),
        "upper_bound": upper.round(4),
        "n_clipped_low": (frame < lower).sum(),
        "n_clipped_high": (frame > upper).sum(),
        "max_before": frame.max().round(4),
        "max_after": clipped.max().round(4),
    })
    return clipped, report


def build_r3(
    r1: pd.DataFrame, scalars: pd.DataFrame, config: Config, weighted: bool
) -> pd.DataFrame:
    """R3 - R1 concatenated with the standardised scalar block.

    Parameters
    ----------
    weighted:
        If True, multiply the scalar block by ``sqrt(48/15)`` so the two blocks
        contribute comparable total variance to the Euclidean distance.

    The block-weighting caveat (Stage 4.4) is the point of running both. With 48
    profile dimensions against 15 scalars, and every column standardised to unit
    variance, the profile block contributes 48/15 ~ 3.2 times the squared distance
    of the scalar block. An unweighted R3 is therefore not "profile plus scalars";
    it is "profile, lightly perturbed by scalars". Reporting both is what
    distinguishes a careful comparison from a naive one.

    Excluded columns are dropped here, and the resulting width is asserted.
    """
    excluded = config.section("representations")["r3_exclude"]
    kept = [c for c in scalars.columns if c not in excluded]

    missing = [c for c in excluded if c not in scalars.columns]
    if missing:
        raise AssertionError(
            f"r3_exclude names columns absent from the scalar frame: {missing}. "
            f"The exclusion silently did not apply."
        )

    expected_scalars = config.section("representations")["r3_scalar_columns"]
    if len(kept) != expected_scalars:
        raise AssertionError(
            f"R3 scalar block must be {expected_scalars} columns after excluding "
            f"{excluded}; got {len(kept)}: {kept}"
        )

    tempered, _ = winsorise_scalars(scalars[kept], config)
    block = standardise(tempered)
    if weighted:
        weight = np.sqrt(config.section("representations")["r3_profile_columns"] / expected_scalars)
        block = block * weight

    combined = pd.concat([r1, block], axis=1)
    expected_width = (config.section("representations")["r3_profile_columns"] + expected_scalars)
    if combined.shape[1] != expected_width:
        raise AssertionError(
            f"R3 must be {expected_width} columns wide (48 profile + {expected_scalars} "
            f"scalars); got {combined.shape[1]}. One of the exclusions did not apply."
        )
    return combined


def impute_remaining_nans(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Fill any residual NaN in a feature matrix with the column median."""
    counts = frame.isna().sum()
    return frame.fillna(frame.median(numeric_only=True)), counts[counts > 0]


# ---------------------------------------------------------------------------
# Diagnostics (Stage 4.5)
# ---------------------------------------------------------------------------

def correlation_diagnostics(
    scalars: pd.DataFrame, config: Config
) -> tuple[pd.DataFrame, list[tuple[str, str, float]]]:
    """Correlation matrix of the scalar features, plus pairs above the flag threshold."""
    threshold = config.section("features")["correlation_flag_threshold"]
    correlation = scalars.corr()
    flagged: list[tuple[str, str, float]] = []
    columns = list(correlation.columns)
    for i, first in enumerate(columns):
        for second in columns[i + 1:]:
            value = correlation.loc[first, second]
            if pd.notna(value) and abs(value) > threshold:
                flagged.append((first, second, round(float(value), 4)))
    return correlation, sorted(flagged, key=lambda t: -abs(t[2]))


def missingness_report(scalars: pd.DataFrame) -> pd.DataFrame:
    """Per-feature NaN count and share, plus a degeneracy check."""
    report = pd.DataFrame({
        "n_missing": scalars.isna().sum(),
        "pct_missing": (100 * scalars.isna().mean()).round(3),
        "n_unique": scalars.nunique(),
        "mean": scalars.mean(numeric_only=True).round(4),
        "std": scalars.std(numeric_only=True).round(4),
        "min": scalars.min(numeric_only=True).round(4),
        "max": scalars.max(numeric_only=True).round(4),
    })
    report["near_constant"] = report["n_unique"] <= 2
    return report
