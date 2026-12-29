"""Streaming aggregation over the hhblock dataset."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.config import Config
from src.data import load as dl
from src.features import preprocess as pp
from src.utils.io import save_interim, load_interim
from src.utils.logging import RunLogger

N_SLOTS = 48


# ---------------------------------------------------------------------------
# Structural assumption check
# ---------------------------------------------------------------------------

def verify_block_containment(config: Config) -> dict[str, Any]:
    """Confirm each household's readings appear in exactly one block file."""
    seen: dict[str, int] = {}
    duplicated: list[str] = []
    for block in dl.list_blocks(config, "hhblock_dataset"):
        ids = pd.read_csv(block.path, usecols=["LCLid"], dtype="string")["LCLid"]
        for lclid in ids.dropna().unique():
            key = str(lclid)
            if key in seen and seen[key] != block.number:
                duplicated.append(key)
            seen[key] = block.number
    return {
        "n_households": len(seen),
        "n_spanning_multiple_blocks": len(set(duplicated)),
        "examples": sorted(set(duplicated))[:10],
        "holds": len(duplicated) == 0,
    }


# ---------------------------------------------------------------------------
# Pass 1 - quality scan
# ---------------------------------------------------------------------------

def scan_day_quality(
    config: Config,
    logger: RunLogger,
    *,
    sample_fraction: float = 0.02,
    rebuild: bool = False,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Stream every block and record per-household-day quality statistics.

    Parameters
    ----------
    sample_fraction:
        Fraction of household-days whose 48 raw values are retained, to estimate
        the global 99.9th percentile used for winsorising (Stage 3.2). At 2% of
        3.47M days this is ~3.3 million values, ample for a 99.9th percentile and
        a few tens of MB rather than the ~670 MB the exact computation needs.
    rebuild:
        Recompute even if ``data/interim/day_index.parquet`` already exists.

    Returns
    -------
    (day_index, sampled_values)
        ``day_index`` has one row per raw household-day with columns ``LCLid``,
        ``day``, ``n_valid``, ``daily_total`` (sum over observed slots only),
        ``block``. ``sampled_values`` is the flat array of sampled half-hourly
        readings.
    """
    cached = None if rebuild else load_interim("day_index", config)
    sample_path = config.path_for("interim") / "hh_value_sample.npy"
    if cached is not None and sample_path.exists():
        print("    reusing cached data/interim/day_index.parquet")
        return cached, np.load(sample_path)

    rng = np.random.default_rng(config["seeds"]["global_seed"])
    slots = dl.hh_columns(config)
    frames: list[pd.DataFrame] = []
    samples: list[np.ndarray] = []

    blocks = dl.list_blocks(config, "hhblock_dataset")
    for i, (block, frame) in enumerate(dl.iter_hhblocks(config, blocks), start=1):
        values = frame[slots].to_numpy(dtype=np.float32, copy=False)
        n_valid = pp.count_valid_halfhours(values)
        # Sum over observed slots only. Days with gaps are therefore understated
        # here; the filtered, interpolated total is recomputed in pass 2. This
        # column exists for the raw distribution analysis in Stage 2.3.
        daily_total = np.nansum(values, axis=1)

        frames.append(pd.DataFrame({
            "LCLid": frame["LCLid"].astype("string"),
            "day": frame["day"],
            "n_valid": n_valid.astype(np.int8),
            "daily_total": daily_total.astype(np.float32),
            "block": np.int16(block.number),
        }))

        take = rng.random(len(values)) < sample_fraction
        if take.any():
            sampled = values[take].ravel()
            samples.append(sampled[np.isfinite(sampled)])

        if i % 20 == 0 or i == len(blocks):
            print(f"    pass 1: {i}/{len(blocks)} blocks", flush=True)

    day_index = pd.concat(frames, ignore_index=True)
    day_index["LCLid"] = day_index["LCLid"].astype("category")
    sampled_values = np.concatenate(samples) if samples else np.array([], dtype=np.float32)

    save_interim(day_index, "day_index", config)
    np.save(sample_path, sampled_values)
    logger.write_sidecar(
        config.path_for("interim") / "day_index.parquet",
        {"n_household_days": int(len(day_index)),
         "n_households": int(day_index["LCLid"].nunique()),
         "sample_fraction": sample_fraction,
         "n_sampled_values": int(sampled_values.size)},
    )
    return day_index, sampled_values


# ---------------------------------------------------------------------------
# Pass 2 - per-household profile accumulation
# ---------------------------------------------------------------------------

@dataclass
class HouseholdProfiles:
    """Every 48-value profile and daily series computed for one household."""

    lclid: str
    mean_profile: np.ndarray            # (48,)
    median_profile: np.ndarray          # (48,)
    weekday_profile: np.ndarray         # (48,)
    weekend_profile: np.ndarray         # (48,)
    season_profiles: dict[str, np.ndarray]
    n_days: int
    n_weekday: int
    n_weekend: int
    n_season: dict[str, int]
    daily_totals: np.ndarray            # (n_days,)
    first_half_profile: np.ndarray      # (48,) - Stage 12.3 temporal validity
    second_half_profile: np.ndarray     # (48,)
    n_first_half: int
    n_second_half: int


def _season_masks(days: pd.Series, config: Config) -> dict[str, np.ndarray]:
    """Boolean mask per season name for a Series of dates."""
    season = dl.season_of(days.dt.month, config)
    return {name: (season == name).to_numpy() for name in config.section("features")["seasons"]}


def aggregate_block(
    frame: pd.DataFrame,
    config: Config,
    winsor_cap: float,
    split_date: pd.Timestamp | None = None,
) -> tuple[list[HouseholdProfiles], dict[str, int]]:
    """Reduce one block to per-household profiles, applying the Stage 3 filters."""
    slots = dl.hh_columns(config)
    values = frame[slots].to_numpy(dtype=np.float32, copy=True)
    days = pd.to_datetime(frame["day"])
    ids = frame["LCLid"].astype(str).to_numpy()

    removed = {"raw": len(values)}

    valid = pp.day_is_valid(values, config)
    removed["low_completeness"] = int((~valid).sum())
    values, days, ids = values[valid], days[valid].reset_index(drop=True), ids[valid]

    values, n_imputed = pp.interpolate_gaps(values)
    removed["imputed_values"] = int(n_imputed.sum())

    raw_totals = values.sum(axis=1)
    zero_mask, excessive_mask = pp.implausible_day_mask(raw_totals, config)
    removed["zero_total"] = int(zero_mask.sum())
    removed["implausible_total"] = int(excessive_mask.sum())
    keep = ~(zero_mask | excessive_mask)
    values, days, ids = values[keep], days[keep].reset_index(drop=True), ids[keep]

    values, n_clipped = pp.winsorise(values, winsor_cap)
    removed["winsorised_values"] = n_clipped

    totals = values.sum(axis=1)
    removed["retained"] = int(len(values))

    if len(values) == 0:
        return [], removed

    is_weekend = days.dt.dayofweek.to_numpy() >= 5
    seasons = _season_masks(days, config)
    day_values = days.to_numpy()

    results: list[HouseholdProfiles] = []
    for lclid in pd.unique(ids):
        mask = ids == lclid
        household = values[mask]
        household_days = day_values[mask]
        weekend_mask = is_weekend[mask]

        season_profiles: dict[str, np.ndarray] = {}
        season_counts: dict[str, int] = {}
        for name, season_mask in seasons.items():
            selected = household[season_mask[mask]]
            season_counts[name] = int(len(selected))
            season_profiles[name] = (
                selected.mean(axis=0) if len(selected) else np.full(N_SLOTS, np.nan, np.float32)
            )

        if split_date is not None:
            first_mask = household_days < np.datetime64(split_date)
        else:
            first_mask = np.zeros(len(household), dtype=bool)
        first_days, second_days = household[first_mask], household[~first_mask]

        results.append(HouseholdProfiles(
            lclid=str(lclid),
            mean_profile=household.mean(axis=0),
            median_profile=np.median(household, axis=0),
            weekday_profile=(household[~weekend_mask].mean(axis=0)
                             if (~weekend_mask).any() else np.full(N_SLOTS, np.nan, np.float32)),
            weekend_profile=(household[weekend_mask].mean(axis=0)
                             if weekend_mask.any() else np.full(N_SLOTS, np.nan, np.float32)),
            season_profiles=season_profiles,
            n_days=int(len(household)),
            n_weekday=int((~weekend_mask).sum()),
            n_weekend=int(weekend_mask.sum()),
            n_season=season_counts,
            daily_totals=totals[mask],
            first_half_profile=(first_days.mean(axis=0) if len(first_days)
                                else np.full(N_SLOTS, np.nan, np.float32)),
            second_half_profile=(second_days.mean(axis=0) if len(second_days)
                                 else np.full(N_SLOTS, np.nan, np.float32)),
            n_first_half=int(len(first_days)),
            n_second_half=int(len(second_days)),
        ))
    return results, removed


def aggregate_profiles(
    config: Config,
    logger: RunLogger,
    winsor_cap: float,
    split_date: pd.Timestamp | None = None,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Run pass 2 over every block and assemble the per-household profile tables.

    Returns
    -------
    (profiles, removals)
        ``profiles`` maps a profile name (``"mean"``, ``"median"``, ``"weekday"``,
        ``"weekend"``, ``"winter"`` ... , ``"first_half"``, ``"second_half"``) to a
        DataFrame of shape (n_households, 48) indexed by LCLid. ``removals`` is the
        per-block filter counter, aggregated, which feeds the Stage 3.5 waterfall.
    """
    slot_names = [f"hh_{i}" for i in range(N_SLOTS)]
    collected: list[HouseholdProfiles] = []
    totals: dict[str, int] = {}

    blocks = dl.list_blocks(config, "hhblock_dataset")
    for i, (block, frame) in enumerate(dl.iter_hhblocks(config, blocks), start=1):
        profiles, removed = aggregate_block(frame, config, winsor_cap, split_date)
        collected.extend(profiles)
        for key, value in removed.items():
            totals[key] = totals.get(key, 0) + value
        if i % 20 == 0 or i == len(blocks):
            print(f"    pass 2: {i}/{len(blocks)} blocks, "
                  f"{len(collected)} households so far", flush=True)

    index = pd.Index([h.lclid for h in collected], name="LCLid")

    def frame_of(getter) -> pd.DataFrame:
        return pd.DataFrame(
            np.vstack([getter(h) for h in collected]).astype(np.float32),
            index=index, columns=slot_names,
        )

    profile_frames: dict[str, pd.DataFrame] = {
        "mean": frame_of(lambda h: h.mean_profile),
        "median": frame_of(lambda h: h.median_profile),
        "weekday": frame_of(lambda h: h.weekday_profile),
        "weekend": frame_of(lambda h: h.weekend_profile),
        "first_half": frame_of(lambda h: h.first_half_profile),
        "second_half": frame_of(lambda h: h.second_half_profile),
    }
    for season in config.section("features")["seasons"]:
        profile_frames[season] = frame_of(lambda h, s=season: h.season_profiles[s])

    counts = pd.DataFrame({
        "n_days": [h.n_days for h in collected],
        "n_weekday": [h.n_weekday for h in collected],
        "n_weekend": [h.n_weekend for h in collected],
        "n_first_half": [h.n_first_half for h in collected],
        "n_second_half": [h.n_second_half for h in collected],
        **{f"n_{s}": [h.n_season[s] for h in collected]
           for s in config.section("features")["seasons"]},
    }, index=index)
    profile_frames["counts"] = counts

    removals = pd.DataFrame([totals])
    logger.log_result("Pass 2 filter totals (all blocks)", totals)
    return profile_frames, removals
