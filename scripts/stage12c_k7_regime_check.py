"""Does a morning-peaked archetype exist in this sample but go unresolved at k = 4?"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.clustering import kmeans as km
from src.config import load_config
from src.utils.io import load_labels, load_matrix, save_table
from src.utils.logging import RunLogger, init_methodology_log, print_environment_banner
from src.utils.seeds import set_global_seeds
from src.validation.internal import internal_metrics
from src.viz.style import slot_to_clock

# Time-of-day regimes as reported by reference [1], used to classify the peak
# half-hour of each cluster onto a comparable scale.
REGIMES: list[tuple[str, int, int]] = [
    ("post-midnight (00:00-05:00)", 0, 9),
    ("early morning (05:00-10:00)", 10, 19),
    ("midday (10:00-14:00)", 20, 27),
    ("afternoon (14:00-17:00)", 28, 33),
    ("evening (17:00-21:00)", 34, 41),
    ("night (21:00-00:00)", 42, 47),
]


def regime_of(peak_slot: int) -> str:
    """Map a peak half-hour index onto reference [1]'s time-of-day regimes."""
    for name, low, high in REGIMES:
        if low <= peak_slot <= high:
            return name
    return "unclassified"


def summarise(labels: np.ndarray, profiles: np.ndarray, raw: np.ndarray,
              label: str) -> pd.DataFrame:
    """Peak time, regime, size and magnitude for every cluster in a solution."""
    rows = []
    for cluster in sorted(np.unique(labels)):
        mask = labels == cluster
        centroid = profiles[mask].mean(axis=0)
        peak = int(np.argmax(centroid))
        rows.append({
            "solution": label,
            "cluster": int(cluster),
            "n_households": int(mask.sum()),
            "pct_of_sample": round(100.0 * mask.sum() / len(labels), 2),
            "peak_halfhour": peak,
            "peak_clock": slot_to_clock(peak),
            "regime": regime_of(peak),
            "mean_daily_kwh": round(float(raw[mask].sum(axis=1).mean()), 3),
        })
    return pd.DataFrame(rows)


def main() -> None:
    config = load_config()
    set_global_seeds(config["seeds"]["global_seed"])
    init_methodology_log(config)
    print_environment_banner()
    logger = RunLogger(config, "Stage 12.5")

    r1 = load_matrix("R1", config)
    profiles = r1.to_numpy(dtype=np.float64)
    raw = pd.read_parquet(
        config.path_for("interim") / "profiles_mean.parquet"
    ).reindex(r1.index).to_numpy(dtype=np.float64)

    primary_labels = load_labels(
        config.section("internal_validation")["primary_algorithm"], config
    )["label"].reindex(r1.index).to_numpy()
    k_final = config.section("selection")["k_final"]

    with logger.timed(f"refit K-means at k=7 (primary solution is k={k_final})"):
        _, labels_k7, meta = km.fit_kmeans(profiles, 7, config)
        metrics_k7 = internal_metrics(profiles, labels_k7)

    primary_summary = summarise(primary_labels, profiles, raw, f"k={k_final} (primary)")
    k7_summary = summarise(labels_k7, profiles, raw, "k=7 (diagnostic)")
    combined = pd.concat([primary_summary, k7_summary], ignore_index=True)

    save_table(combined, "T6_3d_k7_regime_check.csv", config, logger, also_markdown=True)

    primary_regimes = set(primary_summary["regime"])
    k7_regimes = set(k7_summary["regime"])
    newly_resolved = sorted(k7_regimes - primary_regimes)

    print("\n" + combined.to_string(index=False))
    print(f"\nRegimes at k={k_final}: {sorted(primary_regimes)}")
    print(f"Regimes at k=7      : {sorted(k7_regimes)}")
    print(f"Newly resolved at k=7: {newly_resolved if newly_resolved else 'NONE'}")
    print(f"\nk=7 silhouette: {metrics_k7['silhouette']:.4f} "
          f"(k={k_final} primary: see Chapter 5)")

    if newly_resolved:
        verdict = (
            f"Raising the cluster count to seven resolves {len(newly_resolved)} "
            f"time-of-day regime(s) absent from the primary solution: "
            f"{', '.join(newly_resolved)}. Households consuming outside the evening "
            f"window are therefore present in the sample but are absorbed into "
            f"evening-peaked clusters at k = {k_final}, rather than being absent from "
            f"the data. The divergence from reference [1] is attributable to cluster "
            f"count rather than to a substantive difference between the two samples."
        )
    else:
        verdict = (
            f"Raising the cluster count to seven resolves no time-of-day regime "
            f"beyond those already present at k = {k_final}; all seven clusters remain "
            f"within the regimes {sorted(k7_regimes)}. The absence of morning, midday "
            f"and afternoon archetypes is therefore a property of this sample rather "
            f"than an artefact of cluster count, and represents a substantive "
            f"difference from reference [1]'s findings on their subset."
        )
    print("\n" + verdict)


    print(f"\nComplete in {logger.elapsed:.1f}s")


if __name__ == "__main__":
    main()
