"""Stage 12 runner: secondary analyses."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.clustering import kmeans as km
from src.clustering import kshape as ks
from src.config import load_config
from src.features import preprocess as pp
from src.profiling import archetypes as arch
from src.utils.io import load_interim, load_labels, load_matrix, save_json, save_table
from src.utils.logging import RunLogger, init_methodology_log, print_environment_banner
from src.utils.seeds import set_global_seeds
from src.validation import stability as st
from src.viz import figures as fg
from src.viz.style import apply_style


def two_stage_analysis(labels, raw_profiles, scalars, config, logger):
    """Stage 12.1 - split each shape cluster by terciles of mean daily consumption."""
    n_bins = config.section("secondary")["magnitude_bins"]
    raw = raw_profiles.to_numpy(dtype=np.float64)
    magnitude = scalars["mean_daily_kwh"].to_numpy()

    single = arch.within_cluster_correlation(labels, raw)

    two_stage_labels = np.full(len(labels), -1, dtype=int)
    next_id = 0
    for cluster in sorted(u for u in np.unique(labels) if u >= 0):
        mask = labels == cluster
        values = magnitude[mask]
        edges = np.percentile(values, np.linspace(0, 100, n_bins + 1)[1:-1])
        bins = np.digitize(values, edges)
        for b in range(n_bins):
            two_stage_labels[np.flatnonzero(mask)[bins == b]] = next_id
            next_id += 1

    two = arch.within_cluster_correlation(two_stage_labels, raw)

    # Weight each cluster's correlation by its size, so the comparison reflects
    # the sample rather than treating a 20-household cluster as equal to a 2,000.
    single_mean = float(np.average(single["mean_centroid_r"].dropna(),
                                   weights=single.loc[single["mean_centroid_r"].notna(), "n"]))
    two_mean = float(np.average(two["mean_centroid_r"].dropna(),
                                weights=two.loc[two["mean_centroid_r"].notna(), "n"]))
    improvement = 100.0 * (two_mean - single_mean) / abs(single_mean)

    # Per original cluster: the size-weighted mean of its magnitude sub-clusters.
    per_cluster = []
    next_id = 0
    for cluster in sorted(u for u in np.unique(labels) if u >= 0):
        children = list(range(next_id, next_id + n_bins))
        next_id += n_bins
        child_rows = two.loc[two.index.intersection(children)]
        if child_rows.empty:
            continue
        per_cluster.append({
            "cluster": int(cluster),
            "single_stage_r": float(single.loc[cluster, "mean_centroid_r"]),
            "two_stage_r": float(np.average(child_rows["mean_centroid_r"],
                                            weights=child_rows["n"])),
            "n": int(single.loc[cluster, "n"]),
        })
    comparison = pd.DataFrame(per_cluster)
    comparison["improvement_pct"] = (
        100 * (comparison["two_stage_r"] - comparison["single_stage_r"])
        / comparison["single_stage_r"].abs()
    ).round(3)

    summary = {
        "single_stage_mean_r": round(single_mean, 5),
        "two_stage_mean_r": round(two_mean, 5),
        "improvement_pct": round(improvement, 3),
        "n_clusters_single": int(single["mean_centroid_r"].notna().sum()),
        "n_clusters_two_stage": int(two["mean_centroid_r"].notna().sum()),
        "magnitude_bins": n_bins,
        "reference3_published_gain_pct": config.section("secondary")["reference3_published_gain"],
    }
    return comparison, summary, two_stage_labels


def main() -> None:
    config = load_config()
    set_global_seeds(config["seeds"]["global_seed"])
    init_methodology_log(config)
    apply_style(config)
    print_environment_banner()
    logger = RunLogger(config, "Stage 12")

    k_final = config.section("selection")["k_final"]
    primary = config.section("internal_validation")["primary_algorithm"]
    r1 = load_matrix("R1", config)
    r1z = load_matrix("R1z", config)
    scalars = load_matrix("scalars", config)
    raw_profiles = load_interim("profiles_mean", config).reindex(r1.index)
    labels = load_labels(primary, config)["label"].reindex(r1.index).to_numpy()
    labels_kmeans = load_labels("kmeans", config)["label"].reindex(r1.index).to_numpy()
    labels_kshape = load_labels("kshape", config)["label"].reindex(r1.index).to_numpy()

    # -- 12.1 two-stage shape x magnitude ------------------------------------
    with logger.timed("12.1 two-stage shape x magnitude"):
        comparison, summary, two_stage_labels = two_stage_analysis(
            labels, raw_profiles, scalars, config, logger
        )
        save_table(comparison, "T6_4_two_stage_comparison.csv", config, logger,
                   also_markdown=True)
        fg.f6_shape_vs_magnitude(comparison, summary, config, logger)
        gains = summary["reference3_published_gain_pct"]
        print(f"    single-stage r={summary['single_stage_mean_r']:.5f}, "
              f"two-stage r={summary['two_stage_mean_r']:.5f}, "
              f"improvement {summary['improvement_pct']:+.2f}% "
              f"(reference [3] published {gains}% across its three datasets)")

    # -- 12.2 phase-shift investigation ---------------------------------------
    with logger.timed("12.2 K-Shape phase-shift investigation"):
        pairs = ks.find_phase_shifted_pairs(
            r1z.to_numpy(dtype=np.float64), r1.to_numpy(dtype=np.float64), config
        )
        agreement = ks.assignment_agreement_on_pairs(pairs, labels_kshape, labels_kmeans)
        save_table(pairs[pairs["is_phase_shifted"]], "T6_5_phase_shifted_pairs.csv",
                   config, logger)
        fg.f6_phase_shift_pairs(pairs, r1.to_numpy(dtype=np.float64), agreement,
                                config, logger)
        print(f"    {agreement}")

        evidence = ks.shift_invariance_evidence(
            r1.to_numpy(dtype=np.float64), labels_kshape, labels_kmeans
        )
        print("\n" + evidence.attrs["summary"].to_string())

    # -- 12.3 temporal validity ------------------------------------------------
    with logger.timed("12.3 temporal validity"):
        first = load_interim("profiles_first_half", config).reindex(r1.index)
        second = load_interim("profiles_second_half", config).reindex(r1.index)
        usable = first.notna().all(axis=1) & second.notna().all(axis=1)
        print(f"    households with usable profiles in both halves: {int(usable.sum())}")

        first_r1, _ = pp.minmax_normalise(first[usable].to_numpy())
        second_r1, _ = pp.minmax_normalise(second[usable].to_numpy())
        _, labels_first, _ = km.fit_kmeans(first_r1, k_final, config, n_init=10)
        _, labels_second, _ = km.fit_kmeans(second_r1, k_final, config, n_init=10)
        persistence = st.temporal_persistence(labels_first, labels_second)
        print(f"    {persistence}")

    save_json({"two_stage": summary, "phase_shift": agreement,
               "temporal_persistence": persistence},
              "secondary_analyses.json", config)

    split_date = (config.path_for("interim") / "split_date.txt").read_text(encoding="utf-8").strip()


    print(f"\nStage 12 complete in {logger.elapsed:.1f}s")


if __name__ == "__main__":
    main()
