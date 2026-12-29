"""Stage 4 runner: feature engineering and representation building."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.config import load_config
from src.features import build_matrix as bm
from src.features import engineer as eng
from src.features import weather as wx
from src.utils.io import load_interim, save_matrix, save_table
from src.utils.logging import RunLogger, init_methodology_log, print_environment_banner
from src.utils.seeds import set_global_seeds
from src.viz import figures as fg
from src.viz.style import apply_style


def main() -> None:
    config = load_config()
    set_global_seeds(config["seeds"]["global_seed"])
    init_methodology_log(config)
    apply_style(config)
    print_environment_banner()
    logger = RunLogger(config, "Stage 4")

    final_n = config.section("preprocessing")["final_n"]
    day_index = load_interim("day_index", config)
    mean_profiles = load_interim("profiles_mean", config)
    if mean_profiles is None:
        raise SystemExit("Run scripts/stage03_preprocess.py first.")
    households = mean_profiles.index
    print(f"Households carried forward from Stage 3: {len(households)} "
          f"(config final_n = {final_n})")
    if final_n is not None and len(households) != final_n:
        raise SystemExit(
            f"Household count {len(households)} disagrees with the locked final_n {final_n}."
        )

    # -- daily aggregates and thermal sensitivity ---------------------------
    with logger.timed("4.2 daily aggregates"):
        daily_stats = bm.compute_daily_stats(day_index, households, config)
        long_totals = bm.daily_totals_long(day_index, households, config)

    with logger.timed("4.3 thermal sensitivity"):
        thermal = wx.compute_thermal_sensitivity(long_totals, config)
        predictor_comparison = wx.compare_predictors(long_totals, config)
        n_flagged = int(thermal["thermal_flagged"].sum())
        print(f"    fitted for {int(thermal['thermal_r2'].notna().sum())} households, "
              f"{n_flagged} flagged for too few cold days")
        print(f"    median slope {thermal['thermal_slope'].median():.4f} kWh/C, "
              f"median R2 {thermal['thermal_r2'].median():.4f}")
        print(f"    predictor comparison: {predictor_comparison}")

    # -- scalar features ----------------------------------------------------
    with logger.timed("4.2 scalar features"):
        scalars = eng.build_scalar_features(mean_profiles, daily_stats, thermal, config)
        print(f"    {scalars.shape[1]} columns from 16 listed features")

    # -- 4.5 diagnostics ----------------------------------------------------
    with logger.timed("4.5 diagnostics"):
        correlation, flagged = bm.correlation_diagnostics(scalars, config)
        missingness = bm.missingness_report(scalars)
        save_table(correlation.reset_index(names="feature"),
                   "T_A12_feature_correlation.csv", config, logger)
        save_table(missingness.reset_index(names="feature"),
                   "T_A13_feature_missingness.csv", config, logger)
        fg.f4_9_feature_correlation(correlation, config, logger, flagged)
        fg.f4_11_feature_distributions(scalars, config, logger)
        print(f"    pairs with |r| > "
              f"{config.section('features')['correlation_flag_threshold']}: {flagged}")
        print(missingness[missingness["n_missing"] > 0].to_string())

    # -- representations ----------------------------------------------------
    with logger.timed("4.4 representations"):
        r1, degenerate_r1 = bm.build_r1(mean_profiles)
        r1z, degenerate_r1z = bm.build_r1z(mean_profiles)
        r2 = bm.build_r2(load_interim("profiles_weekday", config),
                         load_interim("profiles_weekend", config))

        scalars_imputed, imputed_counts = bm.impute_remaining_nans(scalars)
        excluded = config.section("representations")["r3_exclude"]
        _, winsor_report = bm.winsorise_scalars(
            scalars_imputed[[c for c in scalars_imputed.columns if c not in excluded]], config
        )
        save_table(winsor_report.reset_index(names="feature"),
                   "T_A14_scalar_winsorisation.csv", config, logger)
        print("    scalar winsorisation applied to the R3 block:")
        print(winsor_report[winsor_report[["n_clipped_low", "n_clipped_high"]].sum(axis=1) > 0]
              .to_string())
        r3_unweighted = bm.build_r3(r1, scalars_imputed, config, weighted=False)
        r3_weighted = bm.build_r3(r1, scalars_imputed, config, weighted=True)

        # Median profile, for the Stage 10.5 mean-versus-median robustness check.
        r1_median, _ = bm.build_r1(load_interim("profiles_median", config))

        matrices = {
            "R1": r1, "R1z": r1z, "R2": r2,
            "R3_unweighted": r3_unweighted, "R3_weighted": r3_weighted,
            "R1_median": r1_median,
            "scalars": scalars_imputed,
        }
        for name, frame in matrices.items():
            if frame.isna().to_numpy().any():
                raise SystemExit(f"matrix {name} still contains NaN after imputation")
            save_matrix(frame, name, config, logger)
            print(f"    {name}: {frame.shape}")

        # The width contract, asserted rather than trusted.
        assert r1.shape[1] == 48
        assert r2.shape[1] == 96
        assert r3_unweighted.shape[1] == 63, r3_unweighted.shape
        assert r3_weighted.shape[1] == 63

    # -- T4.3 ---------------------------------------------------------------
    definitions = eng.feature_definitions_table(config)
    save_table(definitions, "T4_3_feature_definitions.csv", config, logger, also_markdown=True)

    # -- log ----------------------------------------------------------------

    print(f"\nStage 4 complete in {logger.elapsed:.1f}s")


if __name__ == "__main__":
    main()
