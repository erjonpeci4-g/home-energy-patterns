"""Stage 3 runner: preprocessing, quality filtering and the locked final n."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src import eda
from src.config import load_config, set_config_value
from src.features import preprocess as pp
from src.features.aggregate import aggregate_profiles
from src.utils.io import load_interim, save_interim, save_table
from src.utils.logging import RunLogger, init_methodology_log, print_environment_banner
from src.utils.seeds import set_global_seeds
from src.viz.style import apply_style


def main() -> None:
    config = load_config()
    set_global_seeds(config["seeds"]["global_seed"])
    init_methodology_log(config)
    apply_style(config)
    print_environment_banner()
    logger = RunLogger(config, "Stage 3")

    prep = config.section("preprocessing")
    day_index = load_interim("day_index", config)
    if day_index is None:
        raise SystemExit("data/interim/day_index.parquet missing. Run scripts/stage02_eda.py first.")

    sampled_values = np.load(config.path_for("interim") / "hh_value_sample.npy")
    winsor_cap = pp.global_percentile_from_sample(sampled_values, prep["winsorise_percentile"])
    print(f"Winsorising cap: {winsor_cap:.4f} kWh per half-hour")

    # Median date splits the study period for the Stage 12.3 temporal validity test.
    days = pd.to_datetime(day_index["day"])
    split_date = days.quantile(0.5)
    print(f"Temporal split date (Stage 12.3): {split_date.date()}")

    # -- pass 2 -------------------------------------------------------------
    with logger.timed("3.1-3.2 pass 2, day filters and profile accumulation"):
        profiles, removals = aggregate_profiles(config, logger, winsor_cap, split_date)
    counts = profiles["counts"]
    print(f"    {len(counts)} households survived day-level filtering")

    # -- 3.3 household inclusion filter -------------------------------------
    coverage = eda.coverage_per_household(day_index, config)
    sensitivity = eda.inclusion_sensitivity(coverage, config)
    min_days = prep["min_valid_days"]
    included = counts.index[counts["n_days"] >= min_days]
    print(f"    {len(included)} households have >= {min_days} retained days")

    # -- 3.4 normalisation, and the degenerate-profile check ----------------
    mean_profiles = profiles["mean"].loc[included]
    r1_values, degenerate_minmax = pp.minmax_normalise(mean_profiles.to_numpy())
    r1z_values, degenerate_z = pp.znormalise(mean_profiles.to_numpy())
    degenerate = degenerate_minmax | degenerate_z
    n_degenerate = int(degenerate.sum())
    print(f"    degenerate (flat) profiles excluded: {n_degenerate}")

    final_index = included[~degenerate]
    final_n = int(len(final_index))

    # -- 3.5 waterfall ------------------------------------------------------
    totals = removals.iloc[0].to_dict()
    n_raw_days = int(len(day_index))
    n_raw_households = int(day_index["LCLid"].nunique())

    after_completeness = n_raw_days - int(totals["low_completeness"])
    after_zero = after_completeness - int(totals["zero_total"])
    after_ceiling = after_zero - int(totals["implausible_total"])

    households_after_day_filters = int(len(counts))
    days_after_household_filter = int(counts.loc[included, "n_days"].sum())
    days_final = int(counts.loc[final_index, "n_days"].sum())

    waterfall = pp.build_waterfall([
        pp.FilterCounts("Raw household-days in hhblock", n_raw_days, n_raw_households, 0,
                        "as published; see the log entry on hhblock pre-filtering"),
        pp.FilterCounts(f"After < {prep['min_valid_halfhours']} readings removed",
                        after_completeness, n_raw_households, int(totals["low_completeness"]),
                        "no-op: the publisher already applied an equivalent filter upstream"),
        pp.FilterCounts("After zero-total days removed", after_zero,
                        households_after_day_filters, int(totals["zero_total"]),
                        "meter off or disconnected"),
        pp.FilterCounts(f"After totals > {prep['max_daily_kwh']:g} kWh removed", after_ceiling,
                        households_after_day_filters, int(totals["implausible_total"]),
                        "judged on the un-winsorised total"),
        pp.FilterCounts(f"After < {min_days} valid days household filter",
                        days_after_household_filter, int(len(included)),
                        after_ceiling - days_after_household_filter,
                        f"{households_after_day_filters - len(included)} households removed"),
        pp.FilterCounts("After degenerate (constant) profiles removed", days_final, final_n,
                        days_after_household_filter - days_final,
                        f"{n_degenerate} households with max == min"),
    ])
    save_table(waterfall, "T4_2_preprocessing_waterfall.csv", config, logger, also_markdown=True)
    print("\n" + waterfall.to_string(index=False))

    # -- persist -------------------------------------------------------------
    for name, frame in profiles.items():
        save_interim(frame.loc[final_index] if name != "counts" else frame.loc[final_index],
                     f"profiles_{name}", config)
    save_interim(pd.DataFrame({"LCLid": final_index}), "final_households", config)
    np.save(config.path_for("interim") / "winsor_cap.npy", np.array([winsor_cap]))
    (config.path_for("interim") / "split_date.txt").write_text(str(split_date.date()), "utf-8")

    # -- lock the final n ----------------------------------------------------
    set_config_value("preprocessing.final_n", final_n)
    print(f"\nFinal n locked in config: {final_n}")


    print(f"\nStage 3 complete in {logger.elapsed:.1f}s")


if __name__ == "__main__":
    main()
