"""Stage 7b runner: near-neighbour alternatives to K-means."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from src.clustering import alternatives as alt
from src.config import load_config
from src.utils.io import load_labels, load_matrix, save_json, save_table
from src.utils.logging import RunLogger, init_methodology_log, print_environment_banner
from src.utils.seeds import set_global_seeds
from src.validation.internal import cluster_size_balance, internal_metrics
from src.viz.style import apply_style

NEWLINE = "\n"


def main() -> None:
    config = load_config()
    set_global_seeds(config["seeds"]["global_seed"])
    init_methodology_log(config)
    apply_style(config)
    print_environment_banner()
    logger = RunLogger(config, "Stage 7b")

    k_final = config.section("selection")["k_final"]
    if k_final is None:
        raise SystemExit("selection.k_final is not locked. Run scripts/stage06_selection.py first.")
    primary = config.section("internal_validation")["primary_algorithm"]
    print(f"k_final = {k_final}, primary = {primary}")

    r1 = load_matrix("R1", config)
    common = r1.to_numpy(dtype=np.float64)
    index = r1.index

    kmeans_labels = load_labels("kmeans", config).loc[index, "label"].to_numpy()

    results: dict[str, np.ndarray] = {}
    metas: dict[str, dict] = {}

    # -- the four alternatives ---------------------------------------------
    with logger.timed("K-medoids (PAM): mean centre -> medoid"):
        labels, _, meta = alt.fit_kmedoids(common, k_final, config)
        results["kmedoids"], metas["kmedoids"] = labels, meta

    with logger.timed("Fuzzy c-means: hard assignment -> graded membership"):
        labels, _, memberships, meta = alt.fit_fuzzy_cmeans(common, k_final, config)
        results["fuzzy_cmeans"], metas["fuzzy_cmeans"] = labels, meta

    with logger.timed("Gaussian mixture: spherical -> per-cluster covariance"):
        labels, _, _, meta = alt.fit_gaussian_mixture(common, k_final, config)
        results["gmm"], metas["gmm"] = labels, meta

    with logger.timed("Spectral: convex Euclidean -> graph-based"):
        labels, _, meta = alt.fit_spectral(common, k_final, config)
        results["spectral"], metas["spectral"] = labels, meta

    # -- comparison, scored in the common space ----------------------------
    metric_keys = ("silhouette", "davies_bouldin", "calinski_harabasz")
    kmeans_metrics = internal_metrics(common, kmeans_labels)
    kmeans_balance = cluster_size_balance(kmeans_labels)
    rows = [{
        "algorithm": "kmeans (primary)",
        "relaxes": "-- reference --",
        "n_evaluated": len(common),
        **{k: kmeans_metrics[k] for k in metric_keys},
        "largest_cluster_pct": kmeans_balance["largest_cluster_pct"],
        "size_entropy": kmeans_balance["size_entropy_normalised"],
        "ari_vs_kmeans": 1.0,
        "runtime_s": None,
    }]

    for name, labels in results.items():
        assigned = labels >= 0
        metrics = internal_metrics(common[assigned], labels[assigned])
        balance = cluster_size_balance(labels)
        rows.append({
            "algorithm": name,
            "relaxes": metas[name]["relaxes"],
            "n_evaluated": int(assigned.sum()),
            **{k: metrics[k] for k in metric_keys},
            "largest_cluster_pct": balance["largest_cluster_pct"],
            "size_entropy": balance["size_entropy_normalised"],
            "ari_vs_kmeans": round(float(adjusted_rand_score(
                kmeans_labels[assigned], labels[assigned])), 4),
            "runtime_s": metas[name]["runtime_s"],
        })

    comparison = pd.DataFrame(rows)
    save_table(comparison, "T5_2e_alternative_algorithms.csv", config, logger, also_markdown=True)
    print(NEWLINE + comparison.to_string(index=False))

    # -- does any alternative beat the primary? ----------------------------
    ref = comparison.iloc[0]
    challengers = comparison.iloc[1:]
    beats_all_three = challengers[
        (challengers["silhouette"] > ref["silhouette"])
        & (challengers["davies_bouldin"] < ref["davies_bouldin"])
        & (challengers["calinski_harabasz"] > ref["calinski_harabasz"])
        & (challengers["largest_cluster_pct"] < 95.0)
    ]
    verdict = (
        "No alternative beats K-means on all three internal metrics; the primary "
        "solution stands unchallenged on the criteria fixed in Stage 8."
        if beats_all_three.empty else
        "Beats K-means on all three internal metrics: "
        + ", ".join(beats_all_three["algorithm"])
        + ". Reported here and discussed in Chapters 5 and 6; the primary solution is "
          "NOT changed, because k and the primary algorithm were fixed before any "
          "result was inspected."
    )
    print(NEWLINE + verdict)

    # -- fuzzy membership: the continuum, quantified -----------------------
    fuzzy_meta = metas["fuzzy_cmeans"]
    membership_table = alt.membership_summary(memberships, results["fuzzy_cmeans"])
    save_table(membership_table, "T5_2f_fuzzy_membership.csv", config, logger, also_markdown=True)
    print(NEWLINE + membership_table.to_string(index=False))

    # -- how much of that ambiguity is the fuzzifier, not the data? --------
    # Membership sharpness depends on m, so one value would misrepresent it. Two
    # reference points computed identically calibrate the scale: well-separated
    # synthetic blobs, and uniform noise.
    with logger.timed("fuzzifier sensitivity, with synthetic calibration"):
        rng = np.random.default_rng(config["seeds"]["global_seed"])
        width = common.shape[1]
        blobs = np.vstack([rng.normal(loc, 0.02, size=(300, width))
                           for loc in (0.1, 0.4, 0.7, 1.0)])
        noise = rng.random((1200, width))
        sweep_rows = []
        for m in config.section("clustering")["alternatives"]["fuzzy_cmeans"]["fuzzifier_sweep"]:
            _, _, _, real_m = alt.fit_fuzzy_cmeans(common, k_final, config, m=m)
            _, _, _, blob_m = alt.fit_fuzzy_cmeans(blobs, k_final, config, m=m)
            _, _, _, noise_m = alt.fit_fuzzy_cmeans(noise, k_final, config, m=m)
            sweep_rows.append({
                "fuzzifier_m": m,
                "this_data_mean_max_membership": real_m["mean_max_membership"],
                "this_data_pct_above_0.7": real_m["pct_confident_above_0.7"],
                "this_data_pct_below_0.5": real_m["pct_ambiguous_below_0.5"],
                "separated_blobs_reference": blob_m["mean_max_membership"],
                "uniform_noise_reference": noise_m["mean_max_membership"],
            })
    sweep = pd.DataFrame(sweep_rows)
    save_table(sweep, "T5_2g_fuzzifier_sensitivity.csv", config, logger, also_markdown=True)
    print(NEWLINE + sweep.to_string(index=False))

    save_json({
        "k_final": int(k_final),
        "primary_algorithm": primary,
        "primary_unchanged": True,
        "verdict": verdict,
        "metadata": metas,
    }, "stage07b_alternatives.json", config)


    print(f"{NEWLINE}Complete in {logger.elapsed:.1f}s")


if __name__ == "__main__":
    main()
