"""Stage 10 runner: stability and robustness."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.clustering import kmeans as km
from src.config import load_config
from src.features import preprocess as pp
from src.utils.io import load_interim, load_labels, load_matrix, save_json, save_table
from src.utils.logging import RunLogger, init_methodology_log, print_environment_banner
from src.utils.seeds import set_global_seeds
from src.validation import stability as st
from src.viz import figures as fg
from src.viz.style import apply_style


def main() -> None:
    config = load_config()
    set_global_seeds(config["seeds"]["global_seed"])
    init_methodology_log(config)
    apply_style(config)
    print_environment_banner()
    logger = RunLogger(config, "Stage 10")

    k_final = config.section("selection")["k_final"]
    primary = config.section("internal_validation")["primary_algorithm"]
    r1 = load_matrix("R1", config)
    common = r1.to_numpy(dtype=np.float64)
    primary_labels = load_labels(primary, config)["label"].reindex(r1.index).to_numpy()

    def refit(matrix: np.ndarray, k: int, seed: int | None = None) -> np.ndarray:
        """Refit the primary algorithm."""
        _, labels, _ = km.fit_kmeans(matrix, k, config, seed=seed, n_init=10)
        return labels

    # -- 10.1 bootstrap ------------------------------------------------------
    with logger.timed(f"10.1 bootstrap stability "
                      f"({config.section('stability')['bootstrap_n']} resamples)"):
        jaccard = st.bootstrap_stability(
            common, primary_labels, lambda m, k: refit(m, k), config, k_final
        )
        save_table(jaccard.reset_index(), "T5_6b_bootstrap_jaccard.csv", config, logger,
                   also_markdown=True)
        fg.f5_13_stability_jaccard(jaccard, config, logger)
        print("\n" + jaccard.to_string())
        unstable = jaccard[jaccard["mean_jaccard"] <
                           config.section("stability")["jaccard_bands"]["reportable"]]
        print(f"    clusters below the 0.60 band: {list(unstable.index)}")

    # -- 10.2 seed sensitivity -----------------------------------------------
    with logger.timed("10.2 seed sensitivity"):
        seed_pairs, seed_summary = st.seed_sensitivity(common, refit, config, k_final)
        save_table(seed_pairs, "T5_6c_seed_sensitivity.csv", config, logger)
        print(f"    {seed_summary}")

    # -- 10.3 / 10.4 / 10.5 perturbations ------------------------------------
    rows: list[dict] = []
    rows.append(st.compare_to_primary(primary_labels, primary_labels,
                                      "PRIMARY (reference)", common))

    with logger.timed("10.3 representation ablation"):
        for name in config.section("stability")["ablation_representations"]:
            matrix = load_matrix(name, config).reindex(r1.index)
            labels = refit(matrix.to_numpy(dtype=np.float64), k_final)
            rows.append(st.compare_to_primary(
                primary_labels, labels, f"Representation: {name}", common))
            print(f"    {name}: ARI {rows[-1]['ari_vs_primary']}")

    with logger.timed("10.4 preprocessing sensitivity"):
        counts = load_interim("profiles_counts", config)
        for threshold in config.section("preprocessing")["min_valid_days_sensitivity"]:
            if threshold == config.section("preprocessing")["min_valid_days"]:
                continue
            keep = counts.index[counts["n_days"] >= threshold]
            keep = r1.index.intersection(keep)
            subset = r1.loc[keep].to_numpy(dtype=np.float64)
            labels = refit(subset, k_final)
            reference = pd.Series(primary_labels, index=r1.index).loc[keep].to_numpy()
            rows.append(st.compare_to_primary(
                reference, labels, f"min_valid_days = {threshold}", subset))
            print(f"    min_valid_days={threshold} (n={len(keep)}): "
                  f"ARI {rows[-1]['ari_vs_primary']}")

    with logger.timed("10.5 mean versus median profiles"):
        median = load_matrix("R1_median", config).reindex(r1.index)
        labels = refit(median.to_numpy(dtype=np.float64), k_final)
        rows.append(st.compare_to_primary(
            primary_labels, labels, "Median profiles instead of mean", common))
        print(f"    median: ARI {rows[-1]['ari_vs_primary']}")

    robustness = pd.DataFrame(rows)
    save_table(robustness, "T5_6_stability.csv", config, logger, also_markdown=True)
    print("\n" + robustness.to_string(index=False))

    save_json({"seed_summary": seed_summary,
               "unstable_clusters": [int(c) for c in unstable.index]},
              "stability.json", config)

    bands = config.section("stability")["jaccard_bands"]

    print(f"\nStage 10 complete in {logger.elapsed:.1f}s")


if __name__ == "__main__":
    main()
