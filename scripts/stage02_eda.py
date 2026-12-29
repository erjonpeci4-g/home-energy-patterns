"""Stage 2 runner: exploratory data analysis."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src import eda
from src.config import load_config
from src.data import load as dl
from src.features import preprocess as pp
from src.features.aggregate import scan_day_quality, verify_block_containment
from src.utils.io import save_table
from src.utils.logging import RunLogger, init_methodology_log, print_environment_banner
from src.utils.seeds import set_global_seeds
from src.viz import figures as fg
from src.viz.style import apply_style


def sample_household_profiles(config: Config, n: int, seed: int) -> pd.DataFrame:  # noqa: F821
    """Mean 48-value profile for ``n`` randomly chosen households, for F4.4/F4.5."""
    rng = np.random.default_rng(seed)
    blocks = dl.list_blocks(config, "hhblock_dataset")
    chosen_blocks = rng.choice(len(blocks), size=min(n, len(blocks)), replace=False)
    slots = dl.hh_columns(config)
    rows: dict[str, np.ndarray] = {}
    for block_index in chosen_blocks:
        frame = dl.read_hhblock(blocks[int(block_index)].path, config)
        values = frame[slots].to_numpy(dtype=np.float32)
        keep = np.count_nonzero(~np.isnan(values), axis=1) == 48
        values, ids = values[keep], frame["LCLid"].astype(str).to_numpy()[keep]
        unique = pd.unique(ids)
        if len(unique) == 0:
            continue
        lclid = str(rng.choice(unique))
        rows[lclid] = values[ids == lclid].mean(axis=0)
        if len(rows) >= n:
            break
    return pd.DataFrame(rows).T


def main() -> None:
    config = load_config()
    set_global_seeds(config["seeds"]["global_seed"])
    init_methodology_log(config)
    apply_style(config)
    print_environment_banner()
    logger = RunLogger(config, "Stage 2")
    seed = config["seeds"]["global_seed"]

    # -- structural assumption behind the two-pass design -------------------
    with logger.timed("2.0 block containment check"):
        containment = verify_block_containment(config)
        print(f"    each household in exactly one block: {containment['holds']}")

    # -- pass 1 -------------------------------------------------------------
    with logger.timed("2.0 pass 1 quality scan over all blocks"):
        day_index, sampled_values = scan_day_quality(config, logger)
    print(f"    {len(day_index):,} household-days, "
          f"{day_index['LCLid'].nunique():,} households")

    # -- 2.1 completeness ---------------------------------------------------
    with logger.timed("2.1 completeness"):
        completeness = eda.completeness_distribution(day_index, config)
        by_month = eda.missingness_by_month(day_index)
        save_table(completeness, "T_A4_completeness_distribution.csv", config, logger)
        save_table(by_month, "T_A5_missingness_by_month.csv", config, logger)
        fg.f4_1_completeness_hist(completeness, config, logger)
        pct_full = float(completeness.loc[completeness["n_valid_halfhours"] == 48, "pct"].sum())
        threshold = config.section("preprocessing")["min_valid_halfhours"]
        pct_valid = float(completeness.loc[completeness["meets_threshold"], "pct"].sum())
        print(f"    {pct_full:.2f}% of household-days have all 48; "
              f"{pct_valid:.2f}% meet the >= {threshold} threshold")

    # -- 2.2 coverage -------------------------------------------------------
    with logger.timed("2.2 coverage per household"):
        coverage = eda.coverage_per_household(day_index, config)
        sensitivity = eda.inclusion_sensitivity(coverage, config)
        save_table(coverage.reset_index(), "T_A6_coverage_per_household.csv", config, logger)
        save_table(sensitivity, "T_A7_inclusion_sensitivity.csv", config, logger)
        fg.f4_2_coverage_per_household(coverage, config, logger)
        print(sensitivity.to_string(index=False))

    # -- 2.3 daily totals ---------------------------------------------------
    with logger.timed("2.3 daily total distribution"):
        percentiles = eda.daily_total_percentiles(day_index, config)
        save_table(percentiles, "T_A8_daily_total_percentiles.csv", config, logger)
        fg.f4_3_daily_total_dist(day_index, percentiles, config, logger)
        winsor_cap = pp.global_percentile_from_sample(
            sampled_values, config.section("preprocessing")["winsorise_percentile"]
        )
        print(f"    half-hourly winsorising cap "
              f"({config.section('preprocessing')['winsorise_percentile']}th pct) "
              f"= {winsor_cap:.4f} kWh, from {sampled_values.size:,} sampled values")

    # -- 2.4 sample profiles ------------------------------------------------
    with logger.timed("2.4 sample household profiles"):
        n_profiles = config.section("eda")["sample_households_profiles"]
        raw = sample_household_profiles(config, n_profiles, seed)
        normalised_values, degenerate = pp.minmax_normalise(raw.to_numpy())
        normalised = pd.DataFrame(normalised_values, index=raw.index, columns=raw.columns)
        fg.f4_4_f4_5_sample_profiles(raw, normalised, config, logger)
        print(f"    {len(raw)} households plotted, {int(degenerate.sum())} degenerate")

    # -- 2.5 aggregate temporal structure -----------------------------------
    with logger.timed("2.5 aggregate temporal structure"):
        aggregate_profiles = eda.aggregate_profiles_by_daytype(config)
        fg.f4_6_weekday_weekend_season(aggregate_profiles, config, logger)
        peak_slot = int(np.argmax(aggregate_profiles["all"].to_numpy()))
        print(f"    aggregate peak at slot {peak_slot} "
              f"({peak_slot // 2:02d}:{'30' if peak_slot % 2 else '00'})")

    # -- 2.6 ACORN ----------------------------------------------------------
    with logger.timed("2.6 ACORN exploration"):
        acorn_profiles, acorn_summary = eda.profiles_by_group(config, "Acorn_grouped")
        fg.f4_7_acorn_profiles(acorn_profiles, acorn_summary, config, logger)
        shape_corr = acorn_summary.attrs["shape_correlation_matrix"]
        save_table(acorn_summary.reset_index(), "T_A9_acorn_consumption.csv", config, logger)
        print(acorn_summary.to_string())
        print("    shape correlations between normalised group profiles:")
        print(shape_corr.to_string())

    # -- 2.7 tariff ---------------------------------------------------------
    with logger.timed("2.7 tariff exploration"):
        tariff_profiles, tariff_summary = eda.profiles_by_group(
            config, "stdorToU", restrict_years=(2013,)
        )
        save_table(tariff_summary.reset_index(), "T_A10_tariff_consumption_2013.csv",
                   config, logger)
        print(tariff_summary.to_string())

    # -- 2.8 weather --------------------------------------------------------
    with logger.timed("2.8 weather linkage"):
        merged = eda.consumption_vs_temperature(day_index, config)
        regression = eda.temperature_regression_summary(merged, config)
        fg.f4_8_temp_vs_consumption(merged, regression, config, logger)
        print(f"    slope below {regression['breakpoint_c']} C: "
              f"{regression.get('slope_below')} kWh/C (R2={regression.get('r2_below')}); "
              f"above: {regression.get('slope_above')} kWh/C "
              f"(R2={regression.get('r2_above')})")

    # -- T4.1 ---------------------------------------------------------------
    summary = eda.build_data_summary(day_index, coverage, config, extra={
        "Winsorising cap (kWh per half-hour)": round(winsor_cap, 4),
        "Aggregate peak half-hour slot": peak_slot,
        "Slope below breakpoint (kWh per C)": regression.get("slope_below"),
        "Slope above breakpoint (kWh per C)": regression.get("slope_above"),
    })
    save_table(summary, "T4_1_data_summary.csv", config, logger, also_markdown=True)

    # -- the written EDA summary the Definition of Done requires -------------
    shape_min = float(shape_corr.to_numpy()[np.triu_indices(len(shape_corr), k=1)].min())

    print(f"\nStage 2 complete in {logger.elapsed:.1f}s")


if __name__ == "__main__":
    from src.config import Config  # noqa: F401  (referenced in the annotation above)
    main()
