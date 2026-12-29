"""Stage 4.2: the sixteen scalar features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import Config

N_SLOTS = 48

# The 17 columns produced, in order. Order is fixed so that R3's column layout is
# stable across runs and the block-weighting in Stage 4.4 always applies to the
# same columns.
FEATURE_COLUMNS: tuple[str, ...] = (
    "mean_daily_kwh",        # 1  magnitude
    "peak_hh",               # 2  clock position (raw)
    "peak_sin", "peak_cos",  # 3  circular encoding of feature 2
    "night_share",           # 4
    "morning_share",         # 5
    "daytime_share",         # 6
    "evening_share",         # 7
    "weekday_weekend_ratio",  # 8
    "winter_summer_ratio",   # 9
    "daily_cv",              # 10
    "load_factor",           # 11
    "base_load_share",       # 12
    "profile_entropy",       # 13
    "thermal_slope",         # 14
    "thermal_r2",            # 15
    "holiday_ratio",         # 16
)


# ---------------------------------------------------------------------------
# 2 and 3 - peak hour and its circular encoding
# ---------------------------------------------------------------------------

def peak_halfhour(profiles: np.ndarray) -> np.ndarray:
    """Feature 2. ``argmax`` of the mean profile: the household's busiest half-hour."""
    return np.argmax(profiles, axis=1).astype(np.int16)


def circular_encoding(peak_slots: np.ndarray, n_slots: int = N_SLOTS) -> tuple[np.ndarray, np.ndarray]:
    """Feature 3. ``sin`` and ``cos`` of ``2*pi*peak/n_slots``."""
    angle = 2.0 * np.pi * peak_slots.astype(np.float64) / n_slots
    return np.sin(angle), np.cos(angle)


# ---------------------------------------------------------------------------
# 4 to 7 - time-window shares
# ---------------------------------------------------------------------------

def window_shares(profiles: np.ndarray, config: Config) -> dict[str, np.ndarray]:
    """Features 4-7. Fraction of the daily total falling in each time window."""
    windows = config.section("features")["windows"]
    totals = profiles.sum(axis=1)
    safe_totals = np.where(totals == 0, np.nan, totals)
    shares: dict[str, np.ndarray] = {}
    for name, segments in windows.items():
        selected = np.zeros(len(profiles), dtype=np.float64)
        for start, end in segments:
            selected += profiles[:, start:end].sum(axis=1)
        shares[f"{name}_share"] = selected / safe_totals
    return shares


def assert_windows_partition(config: Config) -> None:
    """Fail loudly if the configured windows do not cover all 48 slots exactly once."""
    covered: list[int] = []
    for segments in config.section("features")["windows"].values():
        for start, end in segments:
            covered.extend(range(start, end))
    if sorted(covered) != list(range(N_SLOTS)):
        missing = sorted(set(range(N_SLOTS)) - set(covered))
        duplicated = sorted({s for s in covered if covered.count(s) > 1})
        raise ValueError(
            f"features.windows must partition slots 0-47 exactly once. "
            f"Missing: {missing}. Duplicated: {duplicated}."
        )


# ---------------------------------------------------------------------------
# 8 and 9 - behavioural ratios
# ---------------------------------------------------------------------------

def ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Safe elementwise ratio: a zero or non-finite denominator yields NaN."""
    denominator = np.where((denominator == 0) | ~np.isfinite(denominator), np.nan, denominator)
    return numerator / denominator


def weekday_weekend_ratio(weekday_totals: np.ndarray, weekend_totals: np.ndarray) -> np.ndarray:
    """Feature 8. Mean weekday daily total divided by mean weekend daily total."""
    return ratio(weekday_totals, weekend_totals)


def winter_summer_ratio(winter_totals: np.ndarray, summer_totals: np.ndarray) -> np.ndarray:
    """Feature 9. Mean winter daily total divided by mean summer daily total."""
    return ratio(winter_totals, summer_totals)


# ---------------------------------------------------------------------------
# 10 to 13 - shape statistics
# ---------------------------------------------------------------------------

def daily_cv(daily_totals: list[np.ndarray]) -> np.ndarray:
    """Feature 10. Standard deviation of daily totals over their mean."""
    return np.array([
        (np.std(totals) / np.mean(totals)) if len(totals) and np.mean(totals) > 0 else np.nan
        for totals in daily_totals
    ])


def load_factor(profiles: np.ndarray) -> np.ndarray:
    """Feature 11. Mean of the profile divided by its maximum."""
    maxima = profiles.max(axis=1)
    return ratio(profiles.mean(axis=1), maxima)


def base_load_share(profiles: np.ndarray, config: Config) -> np.ndarray:
    """Feature 12. ``(p10 of the profile * 48) / sum of the profile``."""
    percentile = config.section("features")["base_load_percentile"]
    floor = np.percentile(profiles, percentile, axis=1)
    return ratio(floor * profiles.shape[1], profiles.sum(axis=1))


def profile_entropy(profiles: np.ndarray) -> np.ndarray:
    """Feature 13. Shannon entropy of the profile normalised to sum to 1."""
    totals = profiles.sum(axis=1, keepdims=True)
    safe = np.where(totals == 0, np.nan, totals)
    shares = np.clip(profiles / safe, 1e-12, None)
    return -np.sum(shares * np.log(shares), axis=1)


# ---------------------------------------------------------------------------
# 14 and 15 - thermal sensitivity (see also src/features/weather.py)
# ---------------------------------------------------------------------------

def holiday_ratio(holiday_totals: np.ndarray, weekday_totals: np.ndarray) -> np.ndarray:
    """Feature 16. Mean bank-holiday total over mean non-holiday weekday total."""
    return ratio(holiday_totals, weekday_totals)


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------

def build_scalar_features(
    mean_profiles: pd.DataFrame,
    daily_stats: pd.DataFrame,
    thermal: pd.DataFrame,
    config: Config,
) -> pd.DataFrame:
    """Assemble all seventeen scalar feature columns into one frame.

    Parameters
    ----------
    mean_profiles:
        (n_households, 48) mean profile, indexed by LCLid.
    daily_stats:
        Per-household daily aggregates produced by
        :func:`src.features.build_matrix.compute_daily_stats`: mean daily kWh,
        daily CV, and the weekday / weekend / seasonal / holiday means.
    thermal:
        Per-household ``thermal_slope`` and ``thermal_r2`` from
        :mod:`src.features.weather`.

    Returns
    -------
    DataFrame
        Indexed by LCLid, with exactly the columns in :data:`FEATURE_COLUMNS`.
    """
    assert_windows_partition(config)
    profiles = mean_profiles.to_numpy(dtype=np.float64)
    index = mean_profiles.index

    peaks = peak_halfhour(profiles)
    peak_sin, peak_cos = circular_encoding(peaks)
    shares = window_shares(profiles, config)

    aligned_daily = daily_stats.reindex(index)
    aligned_thermal = thermal.reindex(index)

    features = pd.DataFrame(index=index)
    features["mean_daily_kwh"] = aligned_daily["mean_daily_kwh"].to_numpy()
    features["peak_hh"] = peaks
    features["peak_sin"] = peak_sin
    features["peak_cos"] = peak_cos
    for name in ("night", "morning", "daytime", "evening"):
        features[f"{name}_share"] = shares[f"{name}_share"]
    features["weekday_weekend_ratio"] = weekday_weekend_ratio(
        aligned_daily["mean_weekday_kwh"].to_numpy(),
        aligned_daily["mean_weekend_kwh"].to_numpy(),
    )
    features["winter_summer_ratio"] = winter_summer_ratio(
        aligned_daily["mean_winter_kwh"].to_numpy(),
        aligned_daily["mean_summer_kwh"].to_numpy(),
    )
    features["daily_cv"] = aligned_daily["daily_cv"].to_numpy()
    features["load_factor"] = load_factor(profiles)
    features["base_load_share"] = base_load_share(profiles, config)
    features["profile_entropy"] = profile_entropy(profiles)
    features["thermal_slope"] = aligned_thermal["thermal_slope"].to_numpy()
    features["thermal_r2"] = aligned_thermal["thermal_r2"].to_numpy()
    features["holiday_ratio"] = holiday_ratio(
        aligned_daily["mean_holiday_kwh"].to_numpy(),
        aligned_daily["mean_nonholiday_weekday_kwh"].to_numpy(),
    )

    features = features[list(FEATURE_COLUMNS)]
    if list(features.columns) != list(FEATURE_COLUMNS):
        raise AssertionError("scalar feature columns are not in the declared order")
    if features.shape[1] != 17:
        raise AssertionError(
            f"expected 17 scalar columns from the 16 listed features "
            f"(peak_hh contributes a sin/cos pair), got {features.shape[1]}"
        )
    return features


def feature_definitions_table(config: Config) -> pd.DataFrame:
    """T4.3 - every feature with its formula and its justification."""
    windows = config.section("features")["windows"]
    thermal = config.section("features")["thermal"]
    percentile = config.section("features")["base_load_percentile"]
    rows = [
        (1, "mean_daily_kwh", "mean of daily totals (kWh)",
         "Magnitude. Held out of shape clustering by design (Section 3.2); used for "
         "profiling in Stage 11 and as the split variable in the Stage 12.1 two-stage analysis."),
        (2, "peak_hh", "argmax of the mean 48-value profile",
         "The household's busiest half-hour. Among the top SHAP drivers of cluster membership "
         "in reference [1] on this dataset."),
        (3, "peak_sin, peak_cos", "sin and cos of 2*pi*peak_hh/48",
         "Peak hour is circular: slot 47 and slot 0 are 30 minutes apart in time but 47 units "
         "apart on the raw index. The unit-circle encoding makes Euclidean distance monotone "
         "in true circular time difference. Two columns from one feature."),
        (4, "night_share", f"sum of slots {windows['night']} / daily total",
         "22:00-06:00. Base-load behaviour: what the household draws when nobody is acting."),
        (5, "morning_share", f"sum of slots {windows['morning']} / daily total",
         "06:00-10:00. Morning routine intensity, and how compressed it is."),
        (6, "daytime_share", f"sum of slots {windows['daytime']} / daily total",
         "10:00-17:00. Daytime occupancy proxy, separating households with someone at home "
         "during working hours."),
        (7, "evening_share", f"sum of slots {windows['evening']} / daily total",
         "17:00-22:00. The dominant residential peak and the window that matters most for "
         "network capacity and time-of-use tariff design."),
        (8, "weekday_weekend_ratio", "mean weekday total / mean weekend total",
         "A SHAP driver in reference [1]. Below 1.0 indicates weekday absence."),
        (9, "winter_summer_ratio", "mean winter daily total / mean summer daily total",
         "Proxy for electric heating. Gas-heated homes sit near 1.2-1.5; electric primary "
         "heating pushes well above 2. A proxy, since heating fuel is not recorded."),
        (10, "daily_cv", "std of daily totals / mean of daily totals",
         "Routine-driven versus erratic. Also quantifies the cost of averaging across days "
         "(Section 3.1), and is reported per cluster in Stage 11 for that reason."),
        (11, "load_factor", "mean of profile / max of profile",
         "Flatness on (0,1]. The standard power-systems definition, directly interpretable to "
         "an energy audience. Low means peaky."),
        (12, "base_load_share", f"(p{percentile} of profile * 48) / sum of profile",
         "Proportion of consumption that is always-on. Uses the 10th percentile rather than "
         "the minimum so a single anomalous half-hour cannot set the feature."),
        (13, "profile_entropy", "-sum(p_i * log p_i), p = profile normalised to sum 1",
         "Concentration of consumption in time. Maximal at log(48)=3.871 for a uniform day. "
         "Responds to the whole distribution, where load_factor responds only to the peak."),
        (14, "thermal_slope", f"OLS slope of daily total on daily mean temperature, "
             f"days below {thermal['temp_threshold_c']} C, "
             f"minimum {thermal['min_days']} such days",
         "Heating responsiveness. Used to tell weather-sensitive clusters apart."),
        (15, "thermal_r2", "R-squared of that regression",
         "How reliable the slope is. A steep slope with low R2 is noise, not a heating "
         "response, and the pair must be read together."),
        (16, "holiday_ratio", "mean bank-holiday total / mean non-holiday weekday total",
         "Whether the household behaves as if occupied on public holidays, which separates "
         "workplace-driven weekday patterns from other causes."),
    ]
    frame = pd.DataFrame(rows, columns=["#", "feature", "formula", "justification"])
    frame["in_R3"] = ~frame["feature"].isin(config.section("representations")["r3_exclude"])
    return frame
