"""Stage 3: day-level quality filtering, imputation and normalisation."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.config import Config


@dataclass
class FilterCounts:
    """Row and household counts at each filter step, for the Stage 3.5 waterfall."""

    step: str
    household_days: int
    households: int
    removed_household_days: int = 0
    note: str = ""


@dataclass
class DayQualityResult:
    """Outcome of applying the day-level filters to one block."""

    profiles: np.ndarray            # (n_valid_days, 48) float32, gaps interpolated
    index: pd.DataFrame             # LCLid, day, n_valid, daily_total, n_imputed
    counts: list[FilterCounts] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 3.1 Day-level validity and gap interpolation
# ---------------------------------------------------------------------------

def count_valid_halfhours(profiles: np.ndarray) -> np.ndarray:
    """Number of non-null half-hourly readings in each row of a (n, 48) array."""
    return np.count_nonzero(~np.isnan(profiles), axis=1)


def day_is_valid(profiles: np.ndarray, config: Config) -> np.ndarray:
    """Boolean mask of household-days meeting the completeness threshold."""
    threshold = config.section("preprocessing")["min_valid_halfhours"]
    return count_valid_halfhours(profiles) >= threshold


def interpolate_gaps(profiles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate missing slots within each day."""
    filled = profiles.astype(np.float32, copy=True)
    missing = np.isnan(filled)
    n_imputed = missing.sum(axis=1)
    rows_needing_fill = np.flatnonzero(n_imputed > 0)
    slot_positions = np.arange(filled.shape[1], dtype=np.float64)

    for row in rows_needing_fill:
        gaps = missing[row]
        observed = ~gaps
        if not observed.any():
            continue
        filled[row, gaps] = np.interp(
            slot_positions[gaps], slot_positions[observed], filled[row, observed]
        ).astype(np.float32)

    return filled, n_imputed


# ---------------------------------------------------------------------------
# 3.2 Implausible value handling
# ---------------------------------------------------------------------------

def implausible_day_mask(daily_totals: np.ndarray, config: Config) -> tuple[np.ndarray, np.ndarray]:
    """Masks for the two implausibility rules."""
    ceiling = config.section("preprocessing")["max_daily_kwh"]
    return daily_totals == 0.0, daily_totals > ceiling


def winsorise(profiles: np.ndarray, cap: float) -> tuple[np.ndarray, int]:
    """Clip half-hourly values at an upper bound, returning the count clipped."""
    over = profiles > cap
    n_clipped = int(np.count_nonzero(over))
    if n_clipped:
        profiles = profiles.copy()
        profiles[over] = cap
    return profiles, n_clipped


def global_percentile_from_sample(
    samples: np.ndarray, percentile: float
) -> float:
    """Estimate a global percentile of half-hourly values from a random sample."""
    finite = samples[np.isfinite(samples)]
    if finite.size == 0:
        raise ValueError("no finite values in the sample")
    return float(np.percentile(finite, percentile))


# ---------------------------------------------------------------------------
# 3.4 Normalisation
# ---------------------------------------------------------------------------

def minmax_normalise(profiles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-profile min-max normalisation to [0, 1]."""
    profiles = np.asarray(profiles, dtype=np.float64)
    minima = np.nanmin(profiles, axis=1, keepdims=True)
    maxima = np.nanmax(profiles, axis=1, keepdims=True)
    spread = maxima - minima
    degenerate = (spread.ravel() == 0) | ~np.isfinite(spread.ravel())
    safe = np.where(spread == 0, 1.0, spread)
    return ((profiles - minima) / safe).astype(np.float32), degenerate


def znormalise(profiles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-profile z-normalisation to zero mean and unit standard deviation."""
    profiles = np.asarray(profiles, dtype=np.float64)
    means = np.nanmean(profiles, axis=1, keepdims=True)
    stds = np.nanstd(profiles, axis=1, keepdims=True)
    degenerate = (stds.ravel() == 0) | ~np.isfinite(stds.ravel())
    safe = np.where(stds == 0, 1.0, stds)
    return ((profiles - means) / safe).astype(np.float32), degenerate


def minmax_normalise_joint(profiles: np.ndarray, n_parts: int = 2) -> np.ndarray:
    """Min-max normalise a concatenated profile using one shared min and max."""
    profiles = np.asarray(profiles, dtype=np.float64)
    if profiles.shape[1] % n_parts != 0:
        raise ValueError(
            f"width {profiles.shape[1]} is not divisible into {n_parts} equal parts"
        )
    minima = np.nanmin(profiles, axis=1, keepdims=True)
    maxima = np.nanmax(profiles, axis=1, keepdims=True)
    spread = np.where((maxima - minima) == 0, 1.0, maxima - minima)
    return ((profiles - minima) / spread).astype(np.float32)


# ---------------------------------------------------------------------------
# 3.5 Waterfall assembly
# ---------------------------------------------------------------------------

def build_waterfall(counts: list[FilterCounts]) -> pd.DataFrame:
    """Assemble the Stage 3.5 preprocessing waterfall table."""
    frame = pd.DataFrame([{
        "step": c.step,
        "household_days_remaining": c.household_days,
        "households_remaining": c.households,
        "household_days_removed": c.removed_household_days,
        "note": c.note,
    } for c in counts])
    if not frame.empty:
        first = frame["household_days_remaining"].iloc[0]
        frame["pct_of_raw_household_days"] = (
            100 * frame["household_days_remaining"] / first
        ).round(2)
    return frame
