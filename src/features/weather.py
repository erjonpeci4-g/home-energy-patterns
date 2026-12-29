"""Stage 4.3: weather join and per-household thermal sensitivity."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import Config
from src.data import load as dl


def grouped_ols_slope(
    x: np.ndarray, y: np.ndarray, group_codes: np.ndarray, n_groups: int, min_points: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit ``y = a + b*x`` independently within each group, vectorised.

    Returns
    -------
    (slope, r_squared, n_points)
        Groups with fewer than ``min_points`` observations, or with zero variance
        in ``x``, receive NaN for both statistics.
    """
    counts = np.bincount(group_codes, minlength=n_groups).astype(np.float64)
    sum_x = np.bincount(group_codes, weights=x, minlength=n_groups)
    sum_y = np.bincount(group_codes, weights=y, minlength=n_groups)
    sum_xy = np.bincount(group_codes, weights=x * y, minlength=n_groups)
    sum_xx = np.bincount(group_codes, weights=x * x, minlength=n_groups)
    sum_yy = np.bincount(group_codes, weights=y * y, minlength=n_groups)

    covariance = counts * sum_xy - sum_x * sum_y
    variance_x = counts * sum_xx - sum_x ** 2
    variance_y = counts * sum_yy - sum_y ** 2

    usable = (counts >= min_points) & (variance_x > 0)
    slope = np.full(n_groups, np.nan)
    r_squared = np.full(n_groups, np.nan)

    np.divide(covariance, variance_x, out=slope, where=usable)
    denominator = variance_x * variance_y
    valid_r2 = usable & (denominator > 0)
    np.divide(covariance ** 2, denominator, out=r_squared, where=valid_r2)

    return slope, r_squared, counts


def compute_thermal_sensitivity(
    day_totals: pd.DataFrame, config: Config, use_hdd: bool = False
) -> pd.DataFrame:
    """Per-household heating responsiveness.

    Parameters
    ----------
    day_totals:
        Long frame with ``LCLid``, ``day`` and ``daily_total``, restricted to the
        household-days retained by Stage 3.
    use_hdd:
        Regress on Heating Degree Days at the configured base instead of on mean
        temperature. Stage 4.3.5 asks which predictor fits better; running both
        and comparing mean R-squared answers it empirically.

    Returns
    -------
    DataFrame
        Indexed by LCLid with ``thermal_slope``, ``thermal_r2``, ``n_cold_days``
        and ``thermal_flagged`` (True where the day threshold was not met).
    """
    thermal_config = config.section("features")["thermal"]
    threshold = thermal_config["temp_threshold_c"]
    min_days = thermal_config["min_days"]

    weather = dl.load_weather_daily(config)
    predictor = "hdd" if use_hdd else "temp_mean_c"

    # dict.fromkeys de-duplicates while preserving order: when the predictor *is*
    # temp_mean_c, naming it twice would produce a duplicated column and break the
    # subsequent boolean mask.
    weather_columns = list(dict.fromkeys([predictor, "temp_mean_c"]))
    merged = day_totals.merge(
        weather[weather_columns], left_on="day", right_index=True, how="inner"
    )
    # Restrict to cold days: the heating response is what is being measured, and
    # fitting across the whole temperature range would average a real winter
    # response together with a flat summer regime and understate both. Stage 2.8
    # established the breakpoint empirically (-0.339 kWh/C below, -0.096 above).
    cold = merged[merged["temp_mean_c"] < threshold]

    households = pd.Index(day_totals["LCLid"].astype(str).unique(), name="LCLid")
    codes = pd.Categorical(cold["LCLid"].astype(str), categories=households).codes
    keep = codes >= 0

    slope, r_squared, counts = grouped_ols_slope(
        cold.loc[keep, predictor].to_numpy(dtype=np.float64),
        cold.loc[keep, "daily_total"].to_numpy(dtype=np.float64),
        codes[keep], len(households), min_days,
    )

    frame = pd.DataFrame({
        "thermal_slope": slope,
        "thermal_r2": r_squared,
        "n_cold_days": counts.astype(int),
    }, index=households)
    frame["thermal_flagged"] = frame["n_cold_days"] < min_days
    return frame


def compare_predictors(day_totals: pd.DataFrame, config: Config) -> dict[str, float]:
    """Stage 4.3.5 - does mean temperature or HDD fit better?"""
    temperature = compute_thermal_sensitivity(day_totals, config, use_hdd=False)
    degree_days = compute_thermal_sensitivity(day_totals, config, use_hdd=True)
    return {
        "median_r2_temperature": float(temperature["thermal_r2"].median(skipna=True)),
        "median_r2_hdd": float(degree_days["thermal_r2"].median(skipna=True)),
        "mean_r2_temperature": float(temperature["thermal_r2"].mean(skipna=True)),
        "mean_r2_hdd": float(degree_days["thermal_r2"].mean(skipna=True)),
        "n_fitted_temperature": int(temperature["thermal_r2"].notna().sum()),
        "n_fitted_hdd": int(degree_days["thermal_r2"].notna().sum()),
        "median_slope_temperature": float(temperature["thermal_slope"].median(skipna=True)),
        "median_slope_hdd": float(degree_days["thermal_slope"].median(skipna=True)),
    }
