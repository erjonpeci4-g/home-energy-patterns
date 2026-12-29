"""Stage 6 runner: cluster count selection."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.clustering import selection as sel
from src.config import load_config, set_config_value
from src.utils.io import load_matrix, save_json, save_model, save_table
from src.utils.logging import RunLogger, init_methodology_log, print_environment_banner
from src.utils.seeds import set_global_seeds
from src.viz import figures as fg
from src.viz.style import apply_style


def choose_k_final(convergence: pd.DataFrame, sweep: pd.DataFrame, config: Config) -> tuple[int, str]:  # noqa: F821
    """Adjudicate between the criteria and return (k_final, written reasoning)."""
    kmeans = sweep[sweep["algorithm"] == "kmeans"].groupby("k")["silhouette"].mean()
    best_k = int(kmeans.idxmax())
    best_value = float(kmeans.max())
    tolerance = 0.02

    supported = set(convergence[[
        "k_by_silhouette_max", "k_by_davies_bouldin_min",
        "k_by_calinski_harabasz_max", "k_by_elbow", "k_by_dendrogram_gap",
    ]].to_numpy().ravel().tolist())
    supported.discard(None)
    published = config.section("selection")["reference_published_k"]

    candidates = [k for k in kmeans.index
                  if k >= 4 and kmeans[k] >= best_value - tolerance]
    if candidates:
        # Among near-optimal candidates prefer one that another criterion endorses,
        # then the published k, then the smallest.
        endorsed = [k for k in candidates if k in supported]
        if published in candidates:
            chosen = published
            why = (f"k={published} lies within {tolerance} of the best silhouette "
                   f"({kmeans[published]:.4f} against {best_value:.4f} at k={best_k}) and is "
                   f"the value reference [1] published on this dataset, making direct "
                   f"comparison possible.")
        elif endorsed:
            chosen = int(min(endorsed))
            why = (f"k={chosen} is within {tolerance} of the best silhouette and is also "
                   f"selected by at least one other criterion.")
        else:
            chosen = int(min(candidates))
            why = (f"k={chosen} is the smallest k whose silhouette is within {tolerance} of "
                   f"the maximum at k={best_k}.")
    else:
        chosen = best_k
        why = f"k={best_k} maximises mean silhouette and no larger k is competitive."
    return int(chosen), why


def main() -> None:
    config = load_config()
    set_global_seeds(config["seeds"]["global_seed"])
    init_methodology_log(config)
    apply_style(config)
    print_environment_banner()
    logger = RunLogger(config, "Stage 6")

    r1 = load_matrix("R1", config)
    r1z = load_matrix("R1z", config)
    common = r1.to_numpy(dtype=np.float64)
    print(f"R1 {r1.shape}, R1z {r1z.shape}")

    # -- 6.1 / 6.2  K-means sweep across seeds ------------------------------
    with logger.timed("6.1-6.2 K-means sweep, k=2..15 across 10 seeds"):
        kmeans_rows = sel.kmeans_sweep(common, common, config)

    # -- 6.5 Ward -----------------------------------------------------------
    with logger.timed("6.5 Ward linkage and cuts"):
        linkage_matrix = sel.ward_linkage(common, config)
        ward_rows = sel.ward_sweep(linkage_matrix, common, config)
        save_model(linkage_matrix, "ward_linkage", config, logger)
        gap_k = sel.dendrogram_gap_k(linkage_matrix, config.section("selection")["k_max"])
        print(f"    dendrogram largest-gap suggests k={gap_k}")

    # -- 6.4 K-Shape sweep --------------------------------------------------
    # Stratified by the k=8 K-means partition so the subsample preserves the
    # sample's cluster structure rather than merely its size.
    subsample_size = config.section("selection").get("kshape_sweep_subsample")
    subsample_index = None
    if subsample_size is not None and subsample_size < len(common):
        from sklearn.cluster import KMeans
        strata = KMeans(n_clusters=8, n_init=10,
                        random_state=config["seeds"]["global_seed"]).fit_predict(common)
        subsample_index = sel.stratified_subsample(
            len(common), int(subsample_size), strata, config["seeds"]["global_seed"]
        )
        print(f"    K-Shape sweep on a stratified subsample of {len(subsample_index)} "
              f"of {len(common)} households")

    with logger.timed("6.4 K-Shape sweep, k=2..15"):
        kshape_rows = sel.kshape_sweep(r1z.to_numpy(dtype=np.float64), common, config,
                                       subsample_index=subsample_index)

    sweep = pd.concat([kmeans_rows, kshape_rows, ward_rows], ignore_index=True)
    save_table(sweep, "T5_1_k_selection.csv", config, logger)

    # -- 6.3 elbow ----------------------------------------------------------
    kmeans_means = kmeans_rows.groupby("k").mean(numeric_only=True)
    knee = sel.detect_knee(kmeans_means.index.to_numpy(), kmeans_means["inertia"].to_numpy())
    print(f"    kneed elbow at k={knee}")

    fg.f5_1_elbow_kmeans(kmeans_rows, knee, config, logger)
    fg.f5_2_metrics_vs_k(sweep, config, logger)

    # -- 6.6 convergence table ----------------------------------------------
    convergence = sel.convergence_table(sweep, config, extra={"k_by_dendrogram_gap": gap_k})
    convergence["k_by_elbow"] = convergence["k_by_elbow"].fillna(knee)
    save_table(convergence, "T5_1b_k_convergence.csv", config, logger, also_markdown=True)
    print("\n" + convergence.to_string(index=False))

    # -- 6.7 lock k_final ---------------------------------------------------
    k_final, reasoning = choose_k_final(convergence, sweep, config)
    set_config_value("selection.k_final", k_final)
    print(f"\nk_final locked: {k_final}\n{reasoning}")

    fg.f5_3_dendrogram(linkage_matrix, sel.merge_distances(linkage_matrix), k_final,
                       config, logger)

    bands = config.section("selection")["silhouette_bands"]
    silhouette_at_k = float(kmeans_rows[kmeans_rows["k"] == k_final]["silhouette"].mean())
    band = ("strong" if silhouette_at_k >= bands["strong"]
            else "reasonable" if silhouette_at_k >= bands["reasonable"]
            else "weak" if silhouette_at_k >= bands["weak"]
            else "below the weak threshold")

    seed_variance = kmeans_rows.groupby("k")["silhouette"].std()
    save_json({"k_final": k_final, "reasoning": reasoning, "knee": knee,
               "dendrogram_gap_k": gap_k, "silhouette_at_k_final": silhouette_at_k,
               "band": band}, "k_selection.json", config)


    print(f"\nStage 6 complete in {logger.elapsed:.1f}s")


if __name__ == "__main__":
    from src.config import Config  # noqa: F401
    main()
