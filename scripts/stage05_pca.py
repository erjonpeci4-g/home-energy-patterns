"""Stage 5 runner: dimensionality reduction and structure exploration."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.clustering import selection as sel
from src.config import load_config
from src.data import load as dl
from src.utils.io import load_matrix, save_matrix, save_table
from src.utils.logging import RunLogger, init_methodology_log, print_environment_banner
from src.utils.seeds import set_global_seeds
from src.viz import figures as fg
from src.viz.style import apply_style, slot_to_clock


def main() -> None:
    config = load_config()
    set_global_seeds(config["seeds"]["global_seed"])
    init_methodology_log(config)
    apply_style(config)
    print_environment_banner()
    logger = RunLogger(config, "Stage 5")

    r1 = load_matrix("R1", config)
    print(f"R1: {r1.shape}")

    # -- 5.1 / 5.2  PCA, scree and loadings ---------------------------------
    with logger.timed("5.1 PCA on R1"):
        pca, scores, explained = sel.fit_pca(r1, config)
        needed = sel.components_for_variance(
            explained, config.section("representations")["pca_variance_report"]
        )
        print(f"    components for variance targets: {needed}")
        print(f"    PC1 alone explains {100 * explained[0]:.1f}%")

    fg.f4_10_pca_scree_loadings(explained, pca.components_, config, logger)

    loadings = pd.DataFrame(
        pca.components_[:4].T,
        columns=[f"PC{i + 1}" for i in range(4)],
        index=[f"slot_{i}" for i in range(48)],
    )
    loadings.insert(0, "clock", [slot_to_clock(i) for i in range(48)])
    save_table(loadings.reset_index(names="slot"), "T_A15_pca_loadings.csv", config, logger)

    variance_table = pd.DataFrame({
        "component": range(1, len(explained) + 1),
        "explained_variance_ratio": np.round(explained, 6),
        "cumulative": np.round(np.cumsum(explained), 6),
    })
    save_table(variance_table, "T_A16_pca_variance.csv", config, logger)

    # Interpret PC1 and PC2 by where their loadings are extreme, so the Chapter 4
    # description of them is grounded in the numbers rather than in convention.
    interpretation = []
    for i in range(4):
        component = pca.components_[i]
        peak_slot, trough_slot = int(np.argmax(component)), int(np.argmin(component))
        interpretation.append({
            "component": f"PC{i + 1}",
            "explained_pct": round(100 * float(explained[i]), 2),
            "max_loading_at": slot_to_clock(peak_slot),
            "min_loading_at": slot_to_clock(trough_slot),
            "all_same_sign": bool(np.all(component > 0) or np.all(component < 0)),
        })
    interpretation = pd.DataFrame(interpretation)
    print(interpretation.to_string(index=False))

    # -- 5.3 PC scatter coloured by metadata --------------------------------
    metadata = dl.load_households(config).reindex(r1.index)
    with logger.timed("5.3 PC scatter by ACORN and tariff"):
        fg.f5_10_pca_scatter_clusters(
            scores,
            {"ACORN group": metadata["Acorn_grouped"].to_numpy(),
             "Tariff": metadata["stdorToU"].to_numpy()},
            config, logger,
        )

    # How separable are the ACORN groups in PC space? Silhouette of the ACORN
    # labelling in PC space.
    from sklearn.metrics import silhouette_score
    acorn_valid = config.section("external_validation")["acorn_valid_groups"]
    mask = metadata["Acorn_grouped"].isin(acorn_valid).to_numpy()
    acorn_silhouette = float(silhouette_score(
        scores[mask, :10], metadata.loc[mask, "Acorn_grouped"].to_numpy()
    ))
    print(f"    silhouette of the ACORN labelling in the first 10 PCs: {acorn_silhouette:.4f}")

    # -- 5.4 R1_pca for DBSCAN ----------------------------------------------
    with logger.timed("5.4 build R1_pca"):
        r1_pca, _, _ = sel.build_pca_matrix(r1, config)
        save_matrix(r1_pca, "R1_pca", config, logger)
        print(f"    R1_pca: {r1_pca.shape}")

    # -- log ----------------------------------------------------------------

    print(f"\nStage 5 complete in {logger.elapsed:.1f}s")


if __name__ == "__main__":
    main()
