"""Stage 7 runner: the four clustering runs."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from src.clustering import dbscan as db
from src.clustering import hierarchical as hc
from src.clustering import kmeans as km
from src.clustering import kshape as ks
from src.config import load_config
from src.utils.io import load_labels, load_matrix, load_model, save_json, save_labels, save_model, save_table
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
    logger = RunLogger(config, "Stage 7")

    k_final = config.section("selection")["k_final"]
    if k_final is None:
        raise SystemExit("selection.k_final is not locked. Run scripts/stage06_selection.py first.")
    print(f"k_final = {k_final}")

    r1 = load_matrix("R1", config)
    r1z = load_matrix("R1z", config)
    r1_pca = load_matrix("R1_pca", config)
    common = r1.to_numpy(dtype=np.float64)
    index = r1.index

    runtimes: dict[str, float] = {}
    label_sets: dict[str, np.ndarray] = {}

    # -- 7.1 K-means --------------------------------------------------------
    with logger.timed("7.1 K-means"):
        model, labels_kmeans, meta = km.fit_kmeans(common, k_final, config)
        save_labels(labels_kmeans, index, "kmeans", config, logger, extra=meta)
        save_model(model, "kmeans_model", config, logger)
        np.save(config.path_for("models") / "kmeans_centroids.npy", km.cluster_centroids(model))
        fg.f5_5_kmeans_centroids(km.cluster_centroids(model), common, labels_kmeans,
                                 config, logger)
        runtimes["kmeans"] = meta["runtime_s"]
        label_sets["kmeans"] = labels_kmeans
        print(f"    sizes: {np.bincount(labels_kmeans).tolist()}")

    # -- 7.3 Ward -----------------------------------------------------------
    with logger.timed("7.3 Ward"):
        linkage_matrix = load_model("ward_linkage", config)
        labels_ward, centroids_ward, meta_ward = hc.fit_ward(
            common, k_final, config, linkage_matrix=linkage_matrix
        )
        save_labels(labels_ward, index, "ward", config, logger, extra=meta_ward)
        np.save(config.path_for("models") / "ward_centroids.npy", centroids_ward)
        fg.f5_7_ward_centroids(centroids_ward, common, labels_ward, config, logger)
        runtimes["ward"] = meta_ward["runtime_s"]
        label_sets["ward"] = labels_ward
        ward_kmeans_ari = hc.agreement_with(labels_kmeans, labels_ward)
        print(f"    sizes: {np.bincount(labels_ward).tolist()}")
        print(f"    ARI against K-means: {ward_kmeans_ari:.4f}")

    # -- 7.4 K-Shape --------------------------------------------------------
    with logger.timed("7.4 K-Shape"):
        model_ks, labels_kshape, centroids_ks, meta_ks = ks.fit_kshape(
            r1z.to_numpy(dtype=np.float64), k_final, config
        )
        save_labels(labels_kshape, index, "kshape", config, logger, extra=meta_ks)
        np.save(config.path_for("models") / "kshape_centroids.npy", centroids_ks)
        fg.f5_8_kshape_centroids(centroids_ks, r1z.to_numpy(dtype=np.float64), labels_kshape,
                                 config, logger)
        runtimes["kshape"] = meta_ks["runtime_s"]
        label_sets["kshape"] = labels_kshape
        print(f"    sizes: {np.bincount(labels_kshape).tolist()}")

    # -- shift-invariance evidence (7.4) ------------------------------------
    with logger.timed("7.4 shift-invariance evidence"):
        evidence = ks.shift_invariance_evidence(common, labels_kshape, labels_kmeans)
        summary = evidence.attrs["summary"]
        save_table(evidence, "T5_5b_peak_spread_by_algorithm.csv", config, logger)
        print(summary.to_string())

    # -- 7.2 DBSCAN ---------------------------------------------------------
    with logger.timed("7.2 DBSCAN, both spaces"):
        concentration = {
            "R1": db.distance_concentration_ratio(common),
            "R1_pca": db.distance_concentration_ratio(r1_pca.to_numpy(dtype=np.float64)),
        }
        print(f"    distance concentration: {concentration}")

        grids, curves_by_space, knees_by_space = [], {}, {}
        for space_name, matrix in (("R1", common),
                                   ("R1_pca", r1_pca.to_numpy(dtype=np.float64))):
            grid, curves, knees = db.dbscan_grid(matrix, common, config, space_name)
            grids.append(grid)
            curves_by_space[space_name] = curves
            knees_by_space[space_name] = knees
        grid = pd.concat(grids, ignore_index=True)
        save_table(grid, "T5_2b_dbscan_grid.csv", config, logger)

        fg.f5_4_kdistance_dbscan(curves_by_space["R1_pca"], knees_by_space["R1_pca"],
                                 config, logger, space="R1_pca")

        best = db.select_configuration(grid, config)
        failure = db.failure_summary(grid, config)
        print(f"    grid summary: {failure}")

        if best is None:
            print("    NO USABLE DBSCAN CONFIGURATION. Reporting the failure as a finding.")
            # Still produce a label array, from the least-bad configuration, so the
            # comparison table has a DBSCAN row rather than a blank.
            fallback = grid.sort_values("noise_fraction").iloc[0].to_dict()
            best = fallback
            best["usable"] = False
        else:
            best["usable"] = True

        source = common if best["space"] == "R1" else r1_pca.to_numpy(dtype=np.float64)
        from sklearn.cluster import DBSCAN
        labels_dbscan = DBSCAN(eps=float(best["eps"]),
                               min_samples=int(best["min_samples"])).fit_predict(source)
        save_labels(labels_dbscan, index, "dbscan", config, logger,
                    extra={**{k: v for k, v in best.items() if not isinstance(v, (dict, list))},
                           "algorithm": "dbscan"})
        fg.f5_6_dbscan_result(grid[grid["space"] == best["space"]], best, common,
                              labels_dbscan, config, logger)
        runtimes["dbscan"] = float(best.get("runtime_s", np.nan))
        label_sets["dbscan"] = labels_dbscan
        save_json({"best": {k: (v if not isinstance(v, np.generic) else v.item())
                            for k, v in best.items()},
                   "failure_summary": failure, "concentration": concentration},
                  "dbscan_selection.json", config)

    # -- pairwise agreement -------------------------------------------------
    names = list(label_sets)
    agreement = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            agreement.loc[a, b] = round(
                float(adjusted_rand_score(label_sets[a], label_sets[b])), 4
            )
    save_table(agreement.reset_index(names="algorithm"), "T5_3_algorithm_agreement.csv",
               config, logger, also_markdown=True)
    print("\nPairwise ARI:\n" + agreement.to_string())

    save_json({"runtimes_s": runtimes, "k_final": k_final}, "stage7_runtimes.json", config)


    print(f"\nStage 7 complete in {logger.elapsed:.1f}s")


if __name__ == "__main__":
    main()
