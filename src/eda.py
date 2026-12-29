"""Stage 2: exploratory data analysis computations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import Config
from src.data import load as dl


# ---------------------------------------------------------------------------
# 2.1 Completeness
# ---------------------------------------------------------------------------

def completeness_distribution(day_index: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Distribution of the valid half-hour count across all household-days."""
    counts = day_index["n_valid"].value_counts().sort_index()
    frame = counts.rename("n_household_days").reset_index()
    frame.columns = ["n_valid_halfhours", "n_household_days"]
    frame["pct"] = (100 * frame["n_household_days"] / len(day_index)).round(3)
    frame["cumulative_pct"] = frame["pct"].cumsum().round(3)
    threshold = config.section("preprocessing")["min_valid_halfhours"]
    frame["meets_threshold"] = frame["n_valid_halfhours"] >= threshold
    return frame


def missingness_by_month(day_index: pd.DataFrame) -> pd.DataFrame:
    """Mean completeness and household-day volume per calendar month."""
    frame = day_index.assign(month=pd.to_datetime(day_index["day"]).dt.to_period("M"))
    grouped = frame.groupby("month", observed=True).agg(
        n_household_days=("n_valid", "size"),
        mean_valid_halfhours=("n_valid", "mean"),
        pct_complete_48=("n_valid", lambda s: 100 * (s == 48).mean()),
        n_households=("LCLid", "nunique"),
    ).reset_index()
    grouped["month"] = grouped["month"].astype(str)
    return grouped.round(3)


# ---------------------------------------------------------------------------
# 2.2 Coverage per household
# ---------------------------------------------------------------------------

def coverage_per_household(day_index: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Per-household day counts and reading date span."""
    threshold = config.section("preprocessing")["min_valid_halfhours"]
    frame = day_index.assign(is_valid_day=day_index["n_valid"] >= threshold)
    grouped = frame.groupby("LCLid", observed=True).agg(
        n_days_raw=("n_valid", "size"),
        n_valid_days=("is_valid_day", "sum"),
        first_date=("day", "min"),
        last_date=("day", "max"),
        mean_daily_total_raw=("daily_total", "mean"),
    )
    grouped["span_days"] = (
        pd.to_datetime(grouped["last_date"]) - pd.to_datetime(grouped["first_date"])
    ).dt.days + 1
    grouped["pct_days_valid"] = (100 * grouped["n_valid_days"] / grouped["n_days_raw"]).round(2)
    return grouped


def inclusion_sensitivity(coverage: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Households surviving each candidate ``min_valid_days`` threshold."""
    thresholds = config.section("preprocessing")["min_valid_days_sensitivity"]
    total = len(coverage)
    rows = []
    for threshold in thresholds:
        surviving = coverage[coverage["n_valid_days"] >= threshold]
        rows.append({
            "min_valid_days": threshold,
            "n_households": int(len(surviving)),
            "pct_of_households": round(100 * len(surviving) / total, 2),
            "n_households_lost": int(total - len(surviving)),
            "median_valid_days_retained": float(surviving["n_valid_days"].median())
            if len(surviving) else np.nan,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2.3 Daily total distribution
# ---------------------------------------------------------------------------

def daily_total_percentiles(day_index: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Percentiles of daily kWh across all household-days."""
    percentiles = config.section("eda")["percentiles"]
    totals = day_index["daily_total"].to_numpy(dtype=np.float64)
    values = np.percentile(totals, percentiles)
    frame = pd.DataFrame({"percentile": percentiles, "daily_kwh": np.round(values, 4)})
    ceiling = config.section("preprocessing")["max_daily_kwh"]
    frame.attrs["n_zero"] = int((totals == 0).sum())
    frame.attrs["n_above_ceiling"] = int((totals > ceiling).sum())
    frame.attrs["mean"] = float(totals.mean())
    frame.attrs["max"] = float(totals.max())
    return frame


# ---------------------------------------------------------------------------
# 2.5 Aggregate temporal structure
# ---------------------------------------------------------------------------

def aggregate_profiles_by_daytype(
    config: Config, sample_blocks: int | None = None
) -> dict[str, pd.Series]:
    """Mean profile across households, split by day type, season and holiday."""
    sample_blocks = sample_blocks or config.section("eda")["sample_blocks"]
    slots = dl.hh_columns(config)
    blocks = dl.list_blocks(config, "hhblock_dataset")
    stride = max(1, len(blocks) // sample_blocks)
    selected = blocks[::stride][:sample_blocks]
    holidays = set(dl.load_bank_holidays(config))

    sums: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}

    def add(key: str, values: np.ndarray) -> None:
        if len(values) == 0:
            return
        sums[key] = sums.get(key, np.zeros(48)) + np.nansum(values, axis=0)
        counts[key] = counts.get(key, 0) + len(values)

    for block in selected:
        frame = dl.read_hhblock(block.path, config)
        values = frame[slots].to_numpy(dtype=np.float32)
        keep = np.count_nonzero(~np.isnan(values), axis=1) == 48
        values = values[keep]
        days = pd.to_datetime(frame["day"])[keep].reset_index(drop=True)
        if len(values) == 0:
            continue

        weekend = days.dt.dayofweek.to_numpy() >= 5
        is_holiday = days.dt.normalize().isin(holidays).to_numpy()

        add("all", values)
        add("weekday", values[~weekend & ~is_holiday])
        add("weekend", values[weekend])
        add("bank_holiday", values[is_holiday])
        season = dl.season_of(days.dt.month, config).to_numpy()
        for name in config.section("features")["seasons"]:
            add(name, values[season == name])

    return {
        key: pd.Series(sums[key] / counts[key], index=range(48), name=f"{key} (n={counts[key]})")
        for key in sums
    }


# ---------------------------------------------------------------------------
# 2.6 ACORN exploration
# ---------------------------------------------------------------------------

def profiles_by_group(
    config: Config, group_column: str, sample_blocks: int | None = None,
    restrict_years: tuple[int, ...] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean 48-value profile and daily-total summary per metadata group.

    Parameters
    ----------
    group_column:
        A column of ``informations_households.csv``: ``"Acorn_grouped"`` for
        Stage 2.6, ``"stdorToU"`` for Stage 2.7.
    restrict_years:
        Limit to these calendar years. Stage 2.7 restricts the tariff comparison
        to 2013, the year the dynamic Time-of-Use tariff was actually active.

    Returns
    -------
    (profiles, summary)
        ``profiles`` is one mean profile per group. ``summary`` carries the mean
        daily kWh per group with a 95% confidence interval computed across
        households, which is the correct unit for the interval: households are
        the independent observations, days within a household are not.
    """
    metadata = dl.load_households(config)
    slots = dl.hh_columns(config)
    sample_blocks = sample_blocks or config.section("eda")["sample_blocks"]
    blocks = dl.list_blocks(config, "hhblock_dataset")
    stride = max(1, len(blocks) // sample_blocks)
    selected = blocks[::stride][:sample_blocks]

    group_sums: dict[str, np.ndarray] = {}
    group_counts: dict[str, int] = {}
    household_means: list[dict[str, Any]] = []

    for block in selected:
        frame = dl.read_hhblock(block.path, config)
        if restrict_years:
            years = pd.to_datetime(frame["day"]).dt.year
            frame = frame[years.isin(restrict_years)]
            if frame.empty:
                continue
        values = frame[slots].to_numpy(dtype=np.float32)
        keep = np.count_nonzero(~np.isnan(values), axis=1) == 48
        values, ids = values[keep], frame["LCLid"].astype(str).to_numpy()[keep]
        if len(values) == 0:
            continue

        for lclid in pd.unique(ids):
            if lclid not in metadata.index:
                continue
            group = metadata.at[lclid, group_column]
            if pd.isna(group):
                continue
            household = values[ids == lclid]
            group_sums[group] = group_sums.get(group, np.zeros(48)) + household.sum(axis=0)
            group_counts[group] = group_counts.get(group, 0) + len(household)
            household_means.append({
                "LCLid": lclid, "group": group,
                "mean_daily_kwh": float(household.sum(axis=1).mean()),
            })

    profiles = pd.DataFrame(
        {group: group_sums[group] / group_counts[group] for group in sorted(group_sums)},
        index=range(48),
    )

    means = pd.DataFrame(household_means)
    summary = means.groupby("group").agg(
        n_households=("mean_daily_kwh", "size"),
        mean_daily_kwh=("mean_daily_kwh", "mean"),
        std_daily_kwh=("mean_daily_kwh", "std"),
    )
    summary["sem"] = summary["std_daily_kwh"] / np.sqrt(summary["n_households"])
    summary["ci95_low"] = summary["mean_daily_kwh"] - 1.96 * summary["sem"]
    summary["ci95_high"] = summary["mean_daily_kwh"] + 1.96 * summary["sem"]

    # Shape versus level: correlate each group's profile against the others after
    # normalising away level. Near-identical shapes with differing levels is the
    # early signal for the Stage 9 finding, and Stage 2.6 says to look for it here.
    normalised = profiles.apply(lambda c: (c - c.min()) / (c.max() - c.min()))
    summary.attrs["shape_correlation_matrix"] = normalised.corr().round(4)
    return profiles, summary.round(4)


def profiles_by_group_full(
    mean_profiles: pd.DataFrame,
    daily_stats: pd.DataFrame,
    config: Config,
    group_column: str = "Acorn_grouped",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Confirm the sampled group comparison on the full retained sample."""
    metadata = dl.load_households(config).reindex(mean_profiles.index)
    groups = metadata[group_column]

    profiles = pd.DataFrame({
        group: mean_profiles[groups == group].mean(axis=0).to_numpy()
        for group in sorted(groups.dropna().unique())
    }, index=range(mean_profiles.shape[1]))

    aligned = daily_stats.reindex(mean_profiles.index)
    summary = pd.DataFrame({"group": groups, "mean_daily_kwh": aligned["mean_daily_kwh"]})
    summary = summary.dropna(subset=["group"]).groupby("group").agg(
        n_households=("mean_daily_kwh", "size"),
        mean_daily_kwh=("mean_daily_kwh", "mean"),
        std_daily_kwh=("mean_daily_kwh", "std"),
    )
    summary["sem"] = summary["std_daily_kwh"] / np.sqrt(summary["n_households"])
    summary["ci95_low"] = summary["mean_daily_kwh"] - 1.96 * summary["sem"]
    summary["ci95_high"] = summary["mean_daily_kwh"] + 1.96 * summary["sem"]

    normalised = profiles.apply(lambda c: (c - c.min()) / (c.max() - c.min()))
    summary.attrs["shape_correlation_matrix"] = normalised.corr().round(4)
    return profiles, summary.round(4)


# ---------------------------------------------------------------------------
# 2.8 Weather linkage
# ---------------------------------------------------------------------------

def consumption_vs_temperature(day_index: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Aggregate daily consumption joined to daily mean temperature."""
    weather = dl.load_weather_daily(config)
    daily = day_index.groupby("day", observed=True).agg(
        mean_daily_kwh=("daily_total", "mean"),
        n_households=("LCLid", "nunique"),
    ).reset_index()
    daily["day"] = pd.to_datetime(daily["day"])
    merged = daily.merge(
        weather[["temp_mean_c", "temperatureMax", "temperatureMin", "hdd"]],
        left_on="day", right_index=True, how="inner",
    )
    threshold = config.section("eda")["temperature_breakpoint_c"]
    merged["below_breakpoint"] = merged["temp_mean_c"] < threshold
    return merged


def temperature_regression_summary(merged: pd.DataFrame, config: Config) -> dict[str, Any]:
    """Slope of aggregate consumption on temperature, above and below the breakpoint."""
    threshold = config.section("eda")["temperature_breakpoint_c"]
    out: dict[str, Any] = {"breakpoint_c": threshold, "n_days": int(len(merged))}
    for label, subset in (
        ("below", merged[merged["temp_mean_c"] < threshold]),
        ("above", merged[merged["temp_mean_c"] >= threshold]),
        ("all", merged),
    ):
        if len(subset) < 3:
            out[f"slope_{label}"] = np.nan
            continue
        slope, intercept = np.polyfit(subset["temp_mean_c"], subset["mean_daily_kwh"], 1)
        correlation = float(np.corrcoef(subset["temp_mean_c"], subset["mean_daily_kwh"])[0, 1])
        out[f"slope_{label}"] = round(float(slope), 4)
        out[f"intercept_{label}"] = round(float(intercept), 4)
        out[f"r2_{label}"] = round(correlation ** 2, 4)
        out[f"n_{label}"] = int(len(subset))
    return out


# ---------------------------------------------------------------------------
# Headline summary table  (T4.1)
# ---------------------------------------------------------------------------

def build_data_summary(
    day_index: pd.DataFrame,
    coverage: pd.DataFrame,
    config: Config,
    extra: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Assemble ``T4_1_data_summary.csv``: every headline count in one table."""
    metadata = dl.load_households(config)
    days = pd.to_datetime(day_index["day"])
    threshold = config.section("preprocessing")["min_valid_halfhours"]

    rows: list[tuple[str, Any]] = [
        ("Households in metadata registry", int(len(metadata))),
        ("Households with readings", int(day_index["LCLid"].nunique())),
        ("Household-days (raw)", int(len(day_index))),
        ("Household-days meeting completeness threshold",
         int((day_index["n_valid"] >= threshold).sum())),
        ("Completeness threshold (valid half-hours)", threshold),
        ("First reading date", str(days.min().date())),
        ("Last reading date", str(days.max().date())),
        ("Study span (days)", int((days.max() - days.min()).days) + 1),
        ("Household-days with all 48 readings", int((day_index["n_valid"] == 48).sum())),
        ("Pct household-days with all 48 readings",
         round(100 * float((day_index["n_valid"] == 48).mean()), 2)),
        ("Median valid days per household", float(coverage["n_valid_days"].median())),
        ("Mean daily kWh (raw, all household-days)",
         round(float(day_index["daily_total"].mean()), 4)),
    ]
    for group, count in metadata["Acorn_grouped"].value_counts().items():
        rows.append((f"ACORN group: {group}", int(count)))
    for tariff, count in metadata["stdorToU"].value_counts().items():
        rows.append((f"Tariff: {tariff}", int(count)))
    if extra:
        rows.extend(extra.items())

    return pd.DataFrame(rows, columns=["quantity", "value"])
