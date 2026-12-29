"""Stage 8 runner: internal validation and algorithm comparison."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.config import load_config, set_config_value
from src.utils.io import load_json, load_labels, load_matrix, save_json, save_table
from src.utils.logging import RunLogger, init_methodology_log, print_environment_banner
from src.utils.seeds import set_global_seeds
from src.validation import internal as iv
from src.viz import figures as fg
from src.viz.style import apply_style

ALGORITHMS = ("kmeans", "dbscan", "ward", "kshape")

# Reference [1]'s published results on this dataset (4,438 households, k=7).
# Held here rather than in config because it is a literature fact, not a
# parameter: it is never varied, and it belongs next to the comparison that uses it.
REFERENCE1 = {
    "source": "Michalakopoulos et al. (2024), 'A machine learning-based framework for "
              "clustering residential electricity load profiles to enhance demand response "
              "programs', Applied Energy vol. 361 (arXiv:2310.20367). Same dataset (London "
              "Smart Meters), 4,438 households after excluding ~1,100 dynamic-Time-of-Use "
              "households and cleaning.",
    "k": 7,
    "algorithms_compared": "K-means, K-medoids, Agglomerative Clustering (Ward), DBSCAN",
    "note": "Verified against the primary source (their Table 2): K-means and Agglomerative "
            "both reach k=7 across Silhouette, Davies-Bouldin and Calinski-Harabasz; "
            "K-medoids excluded by the authors for consistently low silhouette; DBSCAN is "
            "evaluated separately via a dynamically tuned eps and is not part of that k=7 "
            "table. Two of the seven clusters (~10% of the dataset) showed high internal "
            "dissimilarity and were split further via a second clustering pass, giving 9 "
            "groups in total (their Table 5: that second pass converges on k=4 for both "
            "K-means and Agglomerative). Internal metrics only; no external validation "
            "against any demographic label; no stability analysis.",
}


def select_primary(comparison: pd.DataFrame, config: Config) -> tuple[str, str]:  # noqa: F821
    """Choose the algorithm Stage 11 profiles, with written reasoning."""
    usable = comparison[
        (comparison["n_clusters"] >= 2) & (comparison["largest_cluster_pct"] < 95.0)
    ].copy()
    if usable.empty:
        best = comparison.nlargest(1, "silhouette_common_space").iloc[0]
        return str(best["algorithm"]), "No solution met the usability criteria; the highest " \
                                       "silhouette was selected by default and this is flagged."

    top = usable.nlargest(1, "silhouette_common_space").iloc[0]
    close = usable[usable["silhouette_common_space"] >= top["silhouette_common_space"] - 0.01]
    if len(close) > 1:
        chosen = close.nlargest(1, "size_entropy_normalised").iloc[0]
        reason = (
            f"{chosen['algorithm']} is within 0.01 of the best silhouette "
            f"({chosen['silhouette_common_space']:.4f} against "
            f"{top['silhouette_common_space']:.4f} for {top['algorithm']}) and is the more "
            f"balanced solution (normalised size entropy "
            f"{chosen['size_entropy_normalised']:.3f} against "
            f"{top['size_entropy_normalised']:.3f}), so it yields archetypes covering more "
            f"comparable numbers of households."
        )
    else:
        chosen = top
        reason = (
            f"{chosen['algorithm']} has the highest silhouette in the common space R1 "
            f"({chosen['silhouette_common_space']:.4f}) among solutions meeting the usability "
            f"criteria, with no other solution within 0.01."
        )
    return str(chosen["algorithm"]), reason


def main() -> None:
    config = load_config()
    set_global_seeds(config["seeds"]["global_seed"])
    init_methodology_log(config)
    apply_style(config)
    print_environment_banner()
    logger = RunLogger(config, "Stage 8")

    r1 = load_matrix("R1", config)
    r1z = load_matrix("R1z", config)
    common = r1.to_numpy(dtype=np.float64)
    k_final = config.section("selection")["k_final"]
    runtimes = load_json("stage7_runtimes.json", config).get("runtimes_s", {})

    labels = {name: load_labels(name, config)["label"].to_numpy() for name in ALGORITHMS}

    # -- 8.1 / 8.3 common-space metrics -------------------------------------
    rows: list[dict] = []
    per_sample: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for name, values in labels.items():
        with logger.timed(f"8.1 metrics for {name}"):
            balance = iv.cluster_size_balance(values)
            if name == "dbscan":
                three = iv.dbscan_three_numbers(common, values)
                row = {
                    "algorithm": name,
                    "k": three["n_clusters"],
                    "silhouette_common_space": round(three["silhouette_noise_as_cluster"], 4),
                    "silhouette_excluding_noise": round(three["silhouette_excluding_noise"], 4),
                    "coverage_pct": three["coverage_pct"],
                    "noise_pct": three["noise_pct"],
                }
                # Davies-Bouldin and Calinski-Harabasz on assigned points only,
                # since noise is not a cluster in the sense those metrics assume.
                assigned = values >= 0
                if assigned.sum() and len(np.unique(values[assigned])) >= 2:
                    extra = iv.internal_metrics(common[assigned], values[assigned])
                    row["davies_bouldin"] = round(extra["davies_bouldin"], 4)
                    row["calinski_harabasz"] = round(extra["calinski_harabasz"], 1)
            else:
                metrics = iv.internal_metrics(common, values)
                row = {
                    "algorithm": name,
                    "k": metrics["n_clusters"],
                    "silhouette_common_space": round(metrics["silhouette"], 4),
                    "silhouette_excluding_noise": np.nan,
                    "coverage_pct": 100.0,
                    "noise_pct": 0.0,
                    "davies_bouldin": round(metrics["davies_bouldin"], 4),
                    "calinski_harabasz": round(metrics["calinski_harabasz"], 1),
                }
            row.update(balance)
            row["runtime_s"] = runtimes.get(name, np.nan)
            rows.append(row)

            evaluated = values if name != "dbscan" else values
            if len(np.unique(evaluated)) >= 2:
                per_sample[name] = (iv.per_sample_silhouette(common, evaluated), evaluated)

    comparison = pd.DataFrame(rows)
    save_table(comparison, "T5_2_algorithm_comparison.csv", config, logger, also_markdown=True)
    print("\n" + comparison.to_string(index=False))

    # -- 8.2 native-space metrics (appendix) --------------------------------
    with logger.timed("8.2 native-space SBD evaluation"):
        subsample = config.section("internal_validation")["sbd_subsample_n"]
        native_rows = []
        for name in ("kshape", "kmeans"):
            native = iv.native_space_metrics(
                r1z.to_numpy(dtype=np.float64), labels[name], config,
                subsample_n=subsample, random_state=config["seeds"]["global_seed"],
            )
            native_rows.append({"algorithm": name, "space": "R1z under SBD", **native})
        native = pd.DataFrame(native_rows)
        save_table(native, "T_A17_native_space_metrics.csv", config, logger, also_markdown=True)
        print("\nNative space (NOT comparable with the common-space column):")
        print(native.to_string(index=False))

    # -- 8.5 silhouette diagrams --------------------------------------------
    fg.f5_9_silhouette_diagrams(per_sample, config, logger)

    # -- 8.8 select the primary algorithm -----------------------------------
    # Selected before the reference-comparison row is built, so that row reports
    # the usability-filtered primary algorithm rather than a raw silhouette max
    # that a degenerate solution (e.g. DBSCAN's giant-cluster fit) could win.
    primary, reason = select_primary(comparison, config)
    set_config_value("internal_validation.primary_algorithm", primary)
    print(f"\nPrimary algorithm: {primary}\n{reason}")
    save_json({"primary_algorithm": primary, "reason": reason}, "primary_algorithm.json", config)

    # -- 8.7 comparison against reference [1] -------------------------------
    # REFERENCE1's algorithm/metric fields were verified against the primary
    # source (Michalakopoulos et al. 2024, Table 2) rather than taken from a
    # secondary paraphrase: K-means and Agglomerative Clustering both reach
    # k=7 across Silhouette, Davies-Bouldin and Calinski-Harabasz; K-medoids
    # was excluded by the authors for consistently low silhouette; DBSCAN is
    # evaluated separately with a dynamically tuned eps and is not part of
    # their k=7 comparison table. The dissertation must not attribute "best
    # by silhouette" to DBSCAN, which was never a secondary-source claim this
    # project should have propagated without checking the paper itself.
    reference_row = pd.DataFrame([{
        "study": "This work", "n_households": len(r1), "k": k_final,
        "algorithms": "K-means, DBSCAN, Ward, K-Shape",
        "best_silhouette": float(
            comparison.loc[comparison["algorithm"] == primary, "silhouette_common_space"].iloc[0]
        ),
        "best_algorithm": primary,
        "external_validation": "ACORN + tariff, permutation null, supervised probe",
        "stability_analysis": "bootstrap Jaccard, seed sensitivity, 4 ablations",
    }, {
        "study": "Reference [1]", "n_households": 4438, "k": REFERENCE1["k"],
        "algorithms": REFERENCE1["algorithms_compared"],
        "best_silhouette": np.nan,
        "best_algorithm": "K-means / Agglomerative (both k=7 across all 3 metrics; "
                          "K-medoids excluded for low silhouette)",
        "external_validation": "none", "stability_analysis": "none",
    }])
    save_table(reference_row, "T6_3_comparison_ref1.csv", config, logger, also_markdown=True)

    bands = config.section("selection")["silhouette_bands"]
    best_silhouette = float(comparison["silhouette_common_space"].max())
    band = ("strong" if best_silhouette >= bands["strong"]
            else "reasonable" if best_silhouette >= bands["reasonable"]
            else "weak" if best_silhouette >= bands["weak"]
            else "below the weak threshold")


    print(f"\nStage 8 complete in {logger.elapsed:.1f}s")


if __name__ == "__main__":
    from src.config import Config  # noqa: F401
    main()
