"""End-to-end pipeline: raw download to every artifact, in one command."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# (stage number, description, script). Numbers are the project's stage
# numbers, so `--from 7` resumes at Stage 7. The
# confirmation pass is 3.5: it belongs to Stage 2 conceptually but must run after
# Stage 3, because it confirms the sampled Stage 2 numbers using the full-sample
# per-household profiles that Stage 3 produces.
STAGES: list[tuple[float, str, list[str]]] = [
    (1, "Data acquisition and structural inventory", ["scripts/stage01_inventory.py"]),
    (2, "Exploratory data analysis", ["scripts/stage02_eda.py"]),
    (3, "Preprocessing and quality filtering", ["scripts/stage03_preprocess.py"]),
    (3.5, "Stage 2 confirmation at full n", ["scripts/stage02b_confirm_full.py"]),
    (4, "Feature engineering and representations", ["scripts/stage04_features.py"]),
    (5, "PCA and structure exploration", ["scripts/stage05_pca.py"]),
    (6, "Cluster count selection", ["scripts/stage06_selection.py"]),
    (7, "Clustering runs", ["scripts/stage07_clustering.py"]),
    (7.5, "Near-neighbour alternatives to K-means", ["scripts/stage07b_alternatives.py"]),
    (8, "Internal validation and algorithm comparison", ["scripts/stage08_internal.py"]),
    (9, "External validation", ["scripts/stage09_external.py"]),
    (10, "Stability and robustness", ["scripts/stage10_stability.py"]),
    (11, "Profiling, naming and archetype cards", ["scripts/stage11_profiling.py"]),
    (12, "Secondary analyses", ["scripts/stage12_secondary.py"]),
    (13, "Artifact register regeneration", ["scripts/make_figures.py"]),
]


def run_stage(number: float, description: str, command: list[str]) -> float:
    """Run one stage as a subprocess, returning its runtime in seconds."""
    print("\n" + "=" * 78)
    print(f"STAGE {number}: {description}")
    print("=" * 78, flush=True)
    start = time.perf_counter()
    result = subprocess.run([sys.executable, *command], cwd=REPO_ROOT)
    elapsed = time.perf_counter() - start
    if result.returncode != 0:
        raise SystemExit(f"\nStage {number} failed with exit code {result.returncode}.")
    print(f"\n[Stage {number} completed in {elapsed:.1f}s]", flush=True)
    return elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config/config.yaml")
    # float, not int: the confirmation pass is stage 3.5.
    parser.add_argument("--from", dest="start", type=float, default=1,
                        help="resume from this stage number (e.g. 7, or 3.5)")
    parser.add_argument("--only", type=float, nargs="+",
                        help="run only these stages (e.g. --only 2 3 3.5)")
    parser.add_argument("--skip-download", action="store_true",
                        help="assume the raw data is already downloaded")
    args = parser.parse_args()

    from src.config import load_config
    from src.utils.logging import RunLogger, init_methodology_log, print_environment_banner

    config = load_config(args.config)
    init_methodology_log(config)
    print_environment_banner()
    logger = RunLogger(config, "Pipeline")

    if not args.skip_download and (args.only is None and args.start <= 1):
        from src.data.download import download
        download(config)

    selected = [s for s in STAGES
                if (args.only is not None and s[0] in args.only)
                or (args.only is None and s[0] >= args.start)]

    timings: dict[str, float] = {}
    overall = time.perf_counter()
    for number, description, command in selected:
        timings[f"Stage {number}: {description}"] = round(
            run_stage(number, description, command), 1
        )
    total = time.perf_counter() - overall

    print("\n" + "=" * 78)
    print("PIPELINE COMPLETE")
    print("=" * 78)
    for label, seconds in timings.items():
        print(f"  {seconds:9.1f}s  {label}")
    print(f"  {'-' * 9}")
    print(f"  {total:9.1f}s  TOTAL ({total / 60:.1f} minutes)")

    logger.log_result("End-to-end pipeline runtime", {**timings, "TOTAL_seconds": round(total, 1)})


if __name__ == "__main__":
    main()
