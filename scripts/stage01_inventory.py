"""Stage 1 runner: data acquisition and structural inventory."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.data.inventory import run_stage1
from src.utils.logging import RunLogger, init_methodology_log, print_environment_banner
from src.utils.seeds import set_global_seeds


def main() -> None:
    config = load_config()
    set_global_seeds(config["seeds"]["global_seed"])
    init_methodology_log(config)
    print_environment_banner()

    logger = RunLogger(config, "Stage 1")
    results = run_stage1(config, logger)

    print("\n" + "=" * 70)
    print("STAGE 1 SUMMARY")
    print("=" * 70)
    inv = results["inventory"]
    print(f"Files discovered: {len(inv)}  "
          f"({inv['size_mb'].sum():.0f} MB, {int(inv['n_rows'].fillna(0).sum()):,} rows)")
    print(f"Schema checks: {sum(f.ok for f in results['schema'])}/{len(results['schema'])} pass")
    print(f"Time alignment: {results['alignment']['verdict']} "
          f"(slot 0 at {results['alignment'].get('slot0_clock_times_observed')})")
    hc = results["household_counts"]
    print(f"Households - metadata: {hc['n_in_metadata']}, readings: {hc['n_in_hhblock']}, "
          f"both: {hc['n_in_both']} (portfolio states {hc['portfolio_stated']})")
    dr = results["date_range"]
    print(f"Date range: {dr['first_date']} to {dr['last_date']} "
          f"({dr['n_household_days']:,} household-days)")
    print("\nACORN groups:")
    print(results["acorn"].to_string(index=False))
    print("\nTariff:")
    print(results["tariff"].to_string(index=False))
    print(f"\nTotal runtime: {logger.elapsed:.1f}s")


if __name__ == "__main__":
    main()
