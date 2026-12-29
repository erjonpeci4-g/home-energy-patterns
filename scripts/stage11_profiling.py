"""Stage 11 runner: cluster profiling, naming and archetype cards."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.config import load_config
from src.data import load as dl
from src.profiling import archetypes as arch
from src.profiling import naming as nm
from src.utils.io import load_interim, load_labels, load_matrix, save_table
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
    logger = RunLogger(config, "Stage 11")

    primary = config.section("internal_validation")["primary_algorithm"]
    r1 = load_matrix("R1", config)
    scalars = load_matrix("scalars", config)
    raw_profiles = load_interim("profiles_mean", config).reindex(r1.index)
    metadata = dl.load_households(config).reindex(r1.index)
    labels = load_labels(primary, config)["label"].reindex(r1.index).to_numpy()

    jaccard_path = config.path_for("tables") / "T5_6b_bootstrap_jaccard.csv"
    jaccard = (pd.read_csv(jaccard_path).set_index("cluster")
               if jaccard_path.exists() else None)

    # -- 11.1 per-cluster statistics -----------------------------------------
    with logger.timed("11.1 per-cluster statistics"):
        profiles = arch.cluster_profile_stats(
            labels, r1, raw_profiles, scalars, metadata, config, jaccard
        )
        print(profiles[["n_households", "pct_of_sample", "peak_clock",
                        "mean_daily_kwh"]].to_string())

    # -- 11.2 naming ----------------------------------------------------------
    with logger.timed("11.2 rule-based naming"):
        named = nm.name_clusters(profiles, config)
        profiles_named = profiles.join(named[["name", "name_full", "rules_matched"]])
        save_table(profiles_named.reset_index(), "T6_1_cluster_profiles.csv", config, logger,
                   also_markdown=True)
        save_table(named.reset_index(), "T6_1b_naming_rules.csv", config, logger,
                   also_markdown=True)
        print("\n" + named[["name", "rules_matched"]].to_string())

    # -- 11.3 archetype cards -------------------------------------------------
    with logger.timed("11.3 archetype cards"):
        bands = arch.cluster_centroids_and_bands(labels, r1)
        raw_bands = arch.cluster_centroids_and_bands(labels, raw_profiles)
        for cluster in profiles.index:
            fg.f6_archetype_card(
                int(cluster), named.loc[cluster, "name"], profiles_named.loc[cluster],
                bands[int(cluster)], raw_bands[int(cluster)], config, logger,
                rules_matched=named.loc[cluster, "rules_matched"],
            )
        print(f"    {len(profiles)} archetype cards saved")
        fg.f6_acorn_lift(profiles, named["name"], config, logger)

    # -- 11.4 recommendations --------------------------------------------------
    with logger.timed("11.4 recommendations"):
        recommendations = nm.recommendations(profiles_named, named, config)
        save_table(recommendations, "T6_2_recommendations.csv", config, logger,
                   also_markdown=True)
        print(f"\n{len(recommendations)} recommendations across "
              f"{recommendations['cluster'].nunique()} clusters")
        for _, row in recommendations.iterrows():
            print(f"  C{row['cluster']} [{row['archetype']}]: {row['recommendation']}")


    print(f"\nStage 11 complete in {logger.elapsed:.1f}s")


if __name__ == "__main__":
    main()
