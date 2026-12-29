"""Stage 12.4: archetype-by-archetype comparison against reference [1]."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.config import load_config
from src.utils.io import save_table
from src.utils.logging import RunLogger, init_methodology_log, print_environment_banner

# Reference [1]'s seven main-stage clusters, read from their Figure 6 (per-cluster
# mean/median profiles) and cross-checked against Figure 8 (SHAP: the top five
# features are the coarse bins peak_evening > peak_night > peak_early_morning >
# peak_morning > peak_noon, which dominate every individual half-hour feature).
REF1_CLUSTERS = pd.DataFrame([
    {"ref1_cluster": 0, "shape": "Flat, single evening rise",
     "peak_window": "18:00-20:00", "relative_magnitude": "Modest"},
    {"ref1_cluster": 1, "shape": "Sharp early-morning rise, elevated all day, evening dip",
     "peak_window": "05:00-08:00", "relative_magnitude": "Modest"},
    {"ref1_cluster": 2, "shape": "Broad daytime elevation, strong evening peak",
     "peak_window": "18:00-20:00", "relative_magnitude": "Highest (~5x normalised scale)"},
    {"ref1_cluster": 3, "shape": "Similar to cluster 1, later and higher evening peak",
     "peak_window": "20:00-22:00", "relative_magnitude": "Modest"},
    {"ref1_cluster": 4, "shape": "Gentle midday bump, otherwise flat",
     "peak_window": "10:00-14:00", "relative_magnitude": "Low"},
    {"ref1_cluster": 5, "shape": "Pronounced afternoon peak",
     "peak_window": "15:00-18:00", "relative_magnitude": "Modest"},
    {"ref1_cluster": 6, "shape": "Extreme spike just after midnight, flat rest of day",
     "peak_window": "00:00-02:00", "relative_magnitude": "Very high, briefly"},
]).set_index("ref1_cluster")

# Which of reference [1]'s time-of-day regimes a given cluster of this work's
# primary solution corresponds to, judged by peak window overlap. "none" means no
# cluster in this work's k=4 solution occupies that regime at all.
REGIME_MAP = {
    "evening (17:00-20:00)": ["ref1 clusters 0, 2"],
    "evening/night (20:00-22:00)": ["ref1 cluster 3"],
    "morning (05:00-08:00)": [],
    "midday (10:00-14:00)": [],
    "afternoon (15:00-18:00)": [],
    "post-midnight spike (00:00-02:00)": [],
}


def build_comparison(config) -> pd.DataFrame:  # noqa: ANN001
    """Map this work's k=4 archetypes against reference [1]'s time-of-day regimes."""
    profiles_path = config.path_for("tables") / "T6_1_cluster_profiles.csv"
    own = pd.read_csv(profiles_path).set_index("cluster")

    def regime_for_peak(clock: str) -> str:
        hour = int(clock.split(":")[0])
        if 17 <= hour <= 19:
            return "evening (17:00-20:00)"
        if 20 <= hour <= 22:
            return "evening/night (20:00-22:00)"
        if 5 <= hour <= 8:
            return "morning (05:00-08:00)"
        if 10 <= hour <= 14:
            return "midday (10:00-14:00)"
        if 15 <= hour <= 18:
            return "afternoon (15:00-18:00)"
        if hour <= 2:
            return "post-midnight spike (00:00-02:00)"
        return "other"

    rows = []
    for cluster, row in own.iterrows():
        regime = regime_for_peak(row["peak_clock"])
        matches = REGIME_MAP.get(regime, [])
        rows.append({
            "this_work_cluster": int(cluster),
            "this_work_name": row["name"],
            "this_work_peak_clock": row["peak_clock"],
            "this_work_pct_of_sample": row["pct_of_sample"],
            "time_of_day_regime": regime,
            "matches_ref1_cluster(s)": ", ".join(matches) if matches else "NONE",
        })

    covered = {r["time_of_day_regime"] for r in rows}
    for regime in REGIME_MAP:
        if regime not in covered:
            rows.append({
                "this_work_cluster": None, "this_work_name": "(none - not represented)",
                "this_work_peak_clock": None, "this_work_pct_of_sample": None,
                "time_of_day_regime": regime,
                "matches_ref1_cluster(s)": ", ".join(REGIME_MAP[regime]) if REGIME_MAP[regime] else "n/a",
            })

    return pd.DataFrame(rows)


def main() -> None:
    config = load_config()
    init_methodology_log(config)
    print_environment_banner()
    logger = RunLogger(config, "Stage 12.4")

    save_table(REF1_CLUSTERS.reset_index(), "T6_3b_ref1_cluster_descriptions.csv",
               config, logger, also_markdown=True)

    comparison = build_comparison(config)
    save_table(comparison, "T6_3c_archetype_comparison_ref1.csv", config, logger,
               also_markdown=True)

    print("\nReference [1] clusters (from their Figure 6):")
    print(REF1_CLUSTERS.to_string())
    print("\nRegime coverage of this work's k=4 solution against reference [1]:")
    print(comparison.to_string(index=False))

    unrepresented = [r for r in comparison.to_dict("records")
                     if r["this_work_cluster"] is None]


    print(f"\nStage 12.4 complete in {logger.elapsed:.1f}s")


if __name__ == "__main__":
    main()
