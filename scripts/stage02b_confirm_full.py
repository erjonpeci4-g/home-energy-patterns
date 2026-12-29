"""Stage 2 confirmation pass: verify the sampled EDA headline numbers at full n."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src import eda
from src.config import load_config
from src.features import build_matrix as bm
from src.utils.io import load_interim, save_table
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
    logger = RunLogger(config, "Stage 2 (confirmation)")

    mean_profiles = load_interim("profiles_mean", config)
    day_index = load_interim("day_index", config)
    if mean_profiles is None:
        raise SystemExit("Run scripts/stage03_preprocess.py first.")

    with logger.timed("recompute ACORN comparison at full n"):
        daily_stats = bm.compute_daily_stats(day_index, mean_profiles.index, config)
        profiles, summary = eda.profiles_by_group_full(mean_profiles, daily_stats, config)
        shape_corr = summary.attrs["shape_correlation_matrix"]

    print(f"\nFull sample (n={len(mean_profiles)}):")
    print(summary.to_string())
    print("\nShape correlations between normalised group profiles:")
    print(shape_corr.to_string())

    save_table(summary.reset_index(), "T_A9b_acorn_consumption_full.csv", config, logger,
               also_markdown=True)
    save_table(shape_corr.reset_index(names="group"), "T_A9c_acorn_shape_correlation_full.csv",
               config, logger, also_markdown=True)

    # Regenerate F4.7 from the full sample, replacing the sampled version.
    fg.f4_7_acorn_profiles(profiles, summary, config, logger)

    # Compare against the sampled pass, so "it held" is a checked statement.
    sampled_path = config.path_for("tables") / "T_A9_acorn_consumption.csv"
    comparison = None
    if sampled_path.exists():
        sampled = pd.read_csv(sampled_path).set_index("group")
        shared = summary.index.intersection(sampled.index)
        comparison = pd.DataFrame({
            "sampled_n": sampled.loc[shared, "n_households"],
            "full_n": summary.loc[shared, "n_households"],
            "sampled_mean_kwh": sampled.loc[shared, "mean_daily_kwh"],
            "full_mean_kwh": summary.loc[shared, "mean_daily_kwh"],
        })
        comparison["difference"] = (
            comparison["full_mean_kwh"] - comparison["sampled_mean_kwh"]
        ).round(4)
        comparison["pct_difference"] = (
            100 * comparison["difference"] / comparison["sampled_mean_kwh"]
        ).round(2)
        print("\nSampled versus full:")
        print(comparison.to_string())
        save_table(comparison.reset_index(), "T_A9d_sampled_vs_full.csv", config, logger,
                   also_markdown=True)

    valid = config.section("external_validation")["acorn_valid_groups"]
    present = [g for g in valid if g in shape_corr.columns]
    off_diagonal = shape_corr.loc[present, present].to_numpy()[
        np.triu_indices(len(present), k=1)
    ]
    ordering_holds = bool(
        summary.loc["Affluent", "mean_daily_kwh"]
        > summary.loc["Comfortable", "mean_daily_kwh"]
        > summary.loc["Adversity", "mean_daily_kwh"]
    )


    print(f"\nConfirmation complete in {logger.elapsed:.1f}s")


if __name__ == "__main__":
    main()
