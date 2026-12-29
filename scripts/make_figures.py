"""Stage 13: regenerate every registered artifact from saved results."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.config import load_config
from src.utils.logging import RunLogger, print_environment_banner
from src.viz.style import apply_style

# The artifact register (Stage 13). Filenames here are the
# contract with the writing phase: the dissertation inserts these files, so a
# rename is a breaking change.
CHAPTER4_FIGURES = [
    "F4_1_completeness_hist.png", "F4_2_coverage_per_household.png",
    "F4_3_daily_total_dist.png", "F4_4_sample_profiles_raw.png",
    "F4_5_sample_profiles_norm.png", "F4_6_weekday_weekend_season.png",
    "F4_7_acorn_profiles.png", "F4_8_temp_vs_consumption.png",
    "F4_9_feature_correlation.png", "F4_10_pca_scree_loadings.png",
]
CHAPTER5_FIGURES = [
    "F5_1_elbow_kmeans.png", "F5_2_metrics_vs_k.png", "F5_3_dendrogram.png",
    "F5_4_kdistance_dbscan.png", "F5_5_kmeans_centroids.png", "F5_6_dbscan_result.png",
    "F5_7_ward_centroids.png", "F5_8_kshape_centroids.png",
    "F5_9_silhouette_diagrams.png", "F5_10_pca_scatter_clusters.png",
    "F5_11_acorn_contingency.png", "F5_12_permutation_null.png",
    "F5_13_stability_jaccard.png",
]
CHAPTER6_FIGURES = [
    "F6_acorn_lift.png", "F6_shape_vs_magnitude.png", "F6_phase_shift_pairs.png",
]
TABLES = [
    "T4_1_data_summary.csv", "T4_2_preprocessing_waterfall.csv",
    "T4_3_feature_definitions.csv", "T5_1_k_selection.csv",
    "T5_2_algorithm_comparison.csv", "T5_3_algorithm_agreement.csv",
    "T5_4_external_validation.csv", "T5_5_supervised_probe.csv",
    "T5_6_stability.csv", "T6_1_cluster_profiles.csv",
    "T6_2_recommendations.csv", "T6_3_comparison_ref1.csv",
]

# Artifacts shown in the main body; everything else goes to the appendix.
MAIN_BODY = {
    "F4_4_sample_profiles_raw.png", "F4_5_sample_profiles_norm.png",
    "F4_7_acorn_profiles.png", "F4_9_feature_correlation.png",
    "F5_1_elbow_kmeans.png", "F5_2_metrics_vs_k.png",
    "F5_5_kmeans_centroids.png", "F5_8_kshape_centroids.png",
    "F5_11_acorn_contingency.png", "F5_12_permutation_null.png",
    "F5_13_stability_jaccard.png",
    "T5_2_algorithm_comparison.csv", "T5_4_external_validation.csv",
    "T4_2_preprocessing_waterfall.csv", "T6_1_cluster_profiles.csv",
    "T6_2_recommendations.csv", "T5_6_stability.csv",
}


def verify_register(config, logger) -> pd.DataFrame:
    """Check every registered artifact exists, and report what is missing."""
    figures_dir = config.path_for("figures")
    tables_dir = config.path_for("tables")

    rows = []
    for name in CHAPTER4_FIGURES + CHAPTER5_FIGURES + CHAPTER6_FIGURES:
        path = figures_dir / name
        rows.append({
            "artifact": name, "kind": "figure",
            "chapter": 4 if name.startswith("F4") else 5 if name.startswith("F5") else 6,
            "exists": path.exists(),
            "size_kb": round(path.stat().st_size / 1024, 1) if path.exists() else 0,
            "placement": "main body" if name in MAIN_BODY else "Appendix B",
        })
    for name in TABLES:
        path = tables_dir / name
        rows.append({
            "artifact": name, "kind": "table",
            "chapter": 4 if name.startswith("T4") else 5 if name.startswith("T5") else 6,
            "exists": path.exists(),
            "size_kb": round(path.stat().st_size / 1024, 1) if path.exists() else 0,
            "placement": "main body" if name in MAIN_BODY else "Appendix B",
        })

    # Archetype cards: one per cluster, count discovered rather than assumed.
    cards = sorted(figures_dir.glob("F6_archetype_*.png"))
    for path in cards:
        rows.append({
            "artifact": path.name, "kind": "figure", "chapter": 6, "exists": True,
            "size_kb": round(path.stat().st_size / 1024, 1), "placement": "main body",
        })

    return pd.DataFrame(rows)


def write_results_register(register: pd.DataFrame, config) -> Path:
    """Write ``docs/results_register.md``, mapping every artifact to its section."""
    path = config.path_for("docs") / "results_register.md"
    main_body = register[register["placement"] == "main body"]
    appendix = register[register["placement"] == "Appendix B"]

    lines = [
        "# Results register",
        "",
        "Maps every generated artifact to the chapter section that uses it.",
        "Regenerate everything with `python scripts/make_figures.py`.",
        "",
        "## Main body",
        "",
        f"**{int((main_body['kind'] == 'figure').sum())} figures** and "
        f"**{int((main_body['kind'] == 'table').sum())} tables**.",
        "",
        main_body.drop(columns=["placement"]).to_markdown(index=False),
        "",
        "## Appendix B",
        "",
        appendix.drop(columns=["placement"]).to_markdown(index=False),
        "",
    ]
    missing = register[~register["exists"]]
    if len(missing):
        lines += [
            "## Missing artifacts",
            "",
            "These registered artifacts have not been generated. Run the stage that",
            "produces each, or `python scripts/run_pipeline.py`.",
            "",
            missing[["artifact", "kind", "chapter"]].to_markdown(index=False),
            "",
        ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    config = load_config()
    apply_style(config)
    print_environment_banner()
    logger = RunLogger(config, "Stage 13")

    register = verify_register(config, logger)
    present = int(register["exists"].sum())
    total = len(register)

    print(f"\nArtifact register: {present}/{total} present")
    missing = register[~register["exists"]]
    if len(missing):
        print("\nMissing:")
        print(missing[["artifact", "kind", "chapter"]].to_string(index=False))
    else:
        print("Every registered artifact exists.")

    from src.utils.io import save_table
    save_table(register, "T_A19_artifact_register.csv", config, logger)
    path = write_results_register(register, config)
    print(f"\nWrote {path}")

    main_body = register[(register["placement"] == "main body") & register["exists"]]
    print(f"Main body: {int((main_body['kind'] == 'figure').sum())} figures, "
          f"{int((main_body['kind'] == 'table').sum())} tables "
          f"(Stage 13.0 target: ~12 and ~6)")


if __name__ == "__main__":
    main()
