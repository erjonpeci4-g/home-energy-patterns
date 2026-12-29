"""Stage 1: structural inventory, schema assertions and alignment verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import Config
from src.data import load as dl
from src.utils.io import save_table
from src.utils.logging import RunLogger


@dataclass
class SchemaFinding:
    """The result of checking one file against its expected column list."""

    file: str
    expected: list[str]
    observed: list[str]
    missing: list[str] = field(default_factory=list)
    unexpected: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when every expected column is present. Extra columns are noted
        but are not failures: the dataset may legitimately carry more.
        """
        return not self.missing

    def describe(self) -> str:
        if self.ok and not self.unexpected:
            return f"{self.file}: schema as expected ({len(self.observed)} columns)"
        parts = [f"{self.file}:"]
        if self.missing:
            parts.append(f"MISSING {self.missing}")
        if self.unexpected:
            parts.append(f"additional {self.unexpected[:8]}")
        return " ".join(parts)


# ---------------------------------------------------------------------------
# 1.2 File inventory
# ---------------------------------------------------------------------------

def build_file_inventory(config: Config, count_rows: bool = True) -> pd.DataFrame:
    """Walk the download directory and describe every CSV found."""
    root = config.raw_root()
    records: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*.csv")):
        rel = path.relative_to(root)
        size_mb = round(path.stat().st_size / (1024 * 1024), 3)
        try:
            header = pd.read_csv(path, nrows=0)
            columns = list(header.columns)
        except Exception as exc:  # noqa: BLE001 - a malformed file is a finding
            records.append({
                "relative_path": str(rel), "size_mb": size_mb,
                "n_rows": None, "n_columns": None,
                "columns": f"UNREADABLE: {exc}",
            })
            continue
        n_rows: int | None = None
        if count_rows:
            with path.open("rb") as handle:
                n_rows = max(0, sum(1 for _ in handle) - 1)
        records.append({
            "relative_path": str(rel),
            "size_mb": size_mb,
            "n_rows": n_rows,
            "n_columns": len(columns),
            "columns": ";".join(map(str, columns[:60])),
        })
    return pd.DataFrame.from_records(records)


# ---------------------------------------------------------------------------
# 1.3 Schema assertions
# ---------------------------------------------------------------------------

def check_schema(observed: list[str], expected: list[str], label: str) -> SchemaFinding:
    """Compare an observed column list against the expected one."""
    obs_set, exp_set = set(observed), set(expected)
    return SchemaFinding(
        file=label,
        expected=list(expected),
        observed=list(observed),
        missing=sorted(exp_set - obs_set),
        unexpected=sorted(obs_set - exp_set),
    )


def verify_schemas(config: Config) -> list[SchemaFinding]:
    """Check every file listed in the Stage 1.3 schema table."""
    schema = config.section("schema")
    root = config.raw_root()
    findings: list[SchemaFinding] = []

    hh_expected = list(schema["hhblock_id_columns"]) + dl.hh_columns(config)
    blocks = dl.list_blocks(config, "hhblock_dataset")
    if blocks:
        cols = list(pd.read_csv(blocks[0].path, nrows=0).columns)
        findings.append(check_schema(cols, hh_expected, f"hhblock_dataset/{blocks[0].path.name}"))

    for dataset, expected_key in (
        ("halfhourly_dataset", "halfhourly_columns"),
        ("daily_dataset", "daily_columns"),
    ):
        try:
            sub_blocks = dl.list_blocks(config, dataset)
        except FileNotFoundError:
            findings.append(SchemaFinding(dataset, list(schema[expected_key]), [],
                                          missing=list(schema[expected_key])))
            continue
        if sub_blocks:
            cols = list(pd.read_csv(sub_blocks[0].path, nrows=0).columns)
            findings.append(check_schema(cols, list(schema[expected_key]),
                                         f"{dataset}/{sub_blocks[0].path.name}"))

    for filename, expected_key in (
        ("informations_households.csv", "households_columns"),
        ("weather_daily_darksky.csv", "weather_daily_required"),
        ("uk_bank_holidays.csv", "bank_holidays_columns"),
    ):
        try:
            path = dl._find_file(root, filename)
        except FileNotFoundError:
            findings.append(SchemaFinding(filename, list(schema[expected_key]), [],
                                          missing=list(schema[expected_key])))
            continue
        cols = list(pd.read_csv(path, nrows=0).columns)
        findings.append(check_schema(cols, list(schema[expected_key]), filename))

    return findings


# ---------------------------------------------------------------------------
# 1.4 Time alignment verification  -- the trap
# ---------------------------------------------------------------------------

def verify_time_alignment(config: Config, n_households: int | None = None) -> dict[str, Any]:
    """Confirm empirically what ``hh_0`` means."""
    n_households = n_households or config.section("schema")["alignment_check_households"]
    slots = dl.hh_columns(config)

    hh_blocks = dl.list_blocks(config, "hhblock_dataset")
    half_blocks = {b.number: b for b in dl.list_blocks(config, "halfhourly_dataset")}
    if not hh_blocks or not half_blocks:
        return {"verdict": "SKIPPED", "reason": "one of the two datasets is unavailable"}

    block = hh_blocks[0]
    wide = dl.read_hhblock(block.path, config)
    long = dl.read_halfhourly_block(half_blocks[block.number].path)

    checks: list[dict[str, Any]] = []
    for lclid in list(wide["LCLid"].dropna().unique())[:n_households]:
        wide_rows = wide[wide["LCLid"] == lclid]
        long_rows = long[long["LCLid"] == lclid]
        if wide_rows.empty or long_rows.empty:
            continue

        # Pick a day that is complete in both representations.
        long_rows = long_rows.assign(date=long_rows["tstp"].dt.normalize())
        day_counts = long_rows.groupby("date").size()
        full_days = day_counts[day_counts == 48].index
        candidates = wide_rows[wide_rows["day"].isin(full_days)]
        if candidates.empty:
            continue
        day = candidates["day"].iloc[0]

        wide_vector = candidates.iloc[0][slots].to_numpy(dtype=float)
        day_long = long_rows[long_rows["date"] == day].sort_values("tstp")
        long_vector = day_long["energy_kwh"].to_numpy(dtype=float)
        if len(long_vector) != 48:
            continue

        # Direct match: slot i is the i-th reading in chronological order.
        direct = bool(np.allclose(wide_vector, long_vector, atol=1e-3, equal_nan=True))
        # Best circular shift, to detect an offset convention if direct fails.
        shifts = [
            int(s) for s in range(48)
            if np.allclose(wide_vector, np.roll(long_vector, s), atol=1e-3, equal_nan=True)
        ]
        first_ts = day_long["tstp"].iloc[0]
        checks.append({
            "LCLid": str(lclid),
            "day": str(pd.Timestamp(day).date()),
            "direct_match": direct,
            "matching_shifts": shifts,
            "slot0_timestamp": str(first_ts),
            "slot0_clock": first_ts.strftime("%H:%M"),
            "slot47_clock": day_long["tstp"].iloc[-1].strftime("%H:%M"),
        })

    if not checks:
        return {"verdict": "INCONCLUSIVE",
                "reason": "no household had a day complete in both representations"}

    n_direct = sum(1 for c in checks if c["direct_match"])
    slot0_clocks = sorted({c["slot0_clock"] for c in checks})
    expected = config.section("schema")["expected_first_slot_start"]

    if n_direct == len(checks) and slot0_clocks == [expected]:
        verdict = "CONFIRMED"
    elif n_direct == len(checks):
        verdict = "MATCHES_BUT_OFFSET"
    else:
        verdict = "MISMATCH"

    return {
        "verdict": verdict,
        "n_checked": len(checks),
        "n_direct_match": n_direct,
        "slot0_clock_times_observed": slot0_clocks,
        "slot47_clock_times_observed": sorted({c["slot47_clock"] for c in checks}),
        "expected_slot0_start": expected,
        "detail": checks,
    }


# ---------------------------------------------------------------------------
# 1.4b  Is the hhblock representation already filtered?
# ---------------------------------------------------------------------------

def compare_hhblock_vs_halfhourly_coverage(
    config: Config, n_blocks: int = 5
) -> dict[str, Any]:
    """Check whether ``hhblock`` retains every household-day the raw readings hold."""
    hh_blocks = dl.list_blocks(config, "hhblock_dataset")[:n_blocks]
    half_lookup = {b.number: b for b in dl.list_blocks(config, "halfhourly_dataset")}
    threshold = config.section("preprocessing")["min_valid_halfhours"]
    slots = dl.hh_columns(config)

    rows: list[dict[str, Any]] = []
    for block in hh_blocks:
        if block.number not in half_lookup:
            continue
        wide = dl.read_hhblock(block.path, config)
        wide_values = wide[slots].to_numpy(dtype=np.float32)
        wide_valid = np.count_nonzero(~np.isnan(wide_values), axis=1)

        long = dl.read_halfhourly_block(half_lookup[block.number].path)
        long_counts = (
            long.assign(date=long["tstp"].dt.normalize())
            .groupby(["LCLid", "date"])["energy_kwh"]
            .apply(lambda s: int(s.notna().sum()))
        )

        rows.append({
            "block": block.number,
            "hhblock_household_days": int(len(wide)),
            "halfhourly_household_days": int(len(long_counts)),
            "household_days_absent_from_hhblock": int(len(long_counts) - len(wide)),
            "hhblock_below_threshold": int((wide_valid < threshold).sum()),
            "halfhourly_below_threshold": int((long_counts < threshold).sum()),
            "hhblock_incomplete_days": int((wide_valid < 48).sum()),
            "halfhourly_incomplete_days": int((long_counts < 48).sum()),
        })

    frame = pd.DataFrame(rows)
    total_absent = int(frame["household_days_absent_from_hhblock"].sum())
    total_long = int(frame["halfhourly_household_days"].sum())
    return {
        "per_block": frame,
        "n_blocks_checked": len(frame),
        "total_absent_from_hhblock": total_absent,
        "pct_absent_from_hhblock": round(100 * total_absent / total_long, 3) if total_long else 0.0,
        "hhblock_below_threshold_total": int(frame["hhblock_below_threshold"].sum()),
        "halfhourly_below_threshold_total": int(frame["halfhourly_below_threshold"].sum()),
        "hhblock_is_prefiltered": total_absent > 0
        and int(frame["hhblock_below_threshold"].sum()) == 0,
        "threshold": threshold,
    }


# ---------------------------------------------------------------------------
# 1.5 Household count reconciliation
# ---------------------------------------------------------------------------

def reconcile_household_counts(config: Config) -> dict[str, Any]:
    """Count households in the metadata versus in the actual readings."""
    metadata = dl.load_households(config)
    meta_ids = set(metadata.index.dropna().astype(str))

    block_ids: set[str] = set()
    per_block: list[dict[str, Any]] = []
    for block in dl.list_blocks(config, "hhblock_dataset"):
        ids = pd.read_csv(block.path, usecols=["LCLid"], dtype="string")["LCLid"]
        unique = set(ids.dropna().astype(str).unique())
        block_ids |= unique
        per_block.append({"block": block.number, "n_households": len(unique), "n_rows": len(ids)})

    return {
        "n_in_metadata": len(meta_ids),
        "n_in_hhblock": len(block_ids),
        "n_in_both": len(meta_ids & block_ids),
        "in_metadata_not_in_readings": sorted(meta_ids - block_ids)[:20],
        "n_metadata_only": len(meta_ids - block_ids),
        "in_readings_not_in_metadata": sorted(block_ids - meta_ids)[:20],
        "n_readings_only": len(block_ids - meta_ids),
        "n_blocks": len(per_block),
        "per_block": per_block,
        "portfolio_stated": 5566,
    }


# ---------------------------------------------------------------------------
# 1.6 / 1.7 / 1.8  Date range, ACORN and tariff distributions
# ---------------------------------------------------------------------------

def observe_date_range(config: Config) -> dict[str, Any]:
    """Scan every block for the minimum and maximum reading date and the total
    household-day count. Reads only the ``day`` column, so this is cheap.
    """
    first: pd.Timestamp | None = None
    last: pd.Timestamp | None = None
    total_rows = 0
    for block in dl.list_blocks(config, "hhblock_dataset"):
        days = pd.read_csv(block.path, usecols=["day"], parse_dates=["day"])["day"]
        total_rows += len(days)
        block_min, block_max = days.min(), days.max()
        first = block_min if first is None else min(first, block_min)
        last = block_max if last is None else max(last, block_max)
    return {
        "first_date": str(pd.Timestamp(first).date()) if first is not None else None,
        "last_date": str(pd.Timestamp(last).date()) if last is not None else None,
        "n_household_days": int(total_rows),
        "span_days": int((last - first).days) + 1 if first is not None else None,
    }


def acorn_distribution(config: Config) -> pd.DataFrame:
    """Value counts of ``Acorn_grouped``, marking which values Stage 9 excludes."""
    metadata = dl.load_households(config)
    valid = set(config.section("external_validation")["acorn_valid_groups"])
    counts = metadata["Acorn_grouped"].value_counts(dropna=False).reset_index()
    counts.columns = ["Acorn_grouped", "n_households"]
    counts["included_in_stage9"] = counts["Acorn_grouped"].isin(valid)
    counts["pct"] = (100 * counts["n_households"] / counts["n_households"].sum()).round(2)
    return counts


def tariff_distribution(config: Config) -> pd.DataFrame:
    """Value counts of ``stdorToU``, and the ACORN composition within each tariff."""
    metadata = dl.load_households(config)
    counts = metadata["stdorToU"].value_counts(dropna=False).reset_index()
    counts.columns = ["stdorToU", "n_households"]
    counts["pct"] = (100 * counts["n_households"] / counts["n_households"].sum()).round(2)
    cross = pd.crosstab(metadata["stdorToU"], metadata["Acorn_grouped"], normalize="index")
    for column in cross.columns:
        counts[f"pct_{column}"] = counts["stdorToU"].map(
            (100 * cross[column]).round(2)
        )
    return counts


# ---------------------------------------------------------------------------
# Stage driver
# ---------------------------------------------------------------------------

def run_stage1(config: Config, logger: RunLogger) -> dict[str, Any]:
    """Execute Stage 1 end to end and write its artifacts."""
    results: dict[str, Any] = {}

    with logger.timed("1.2 file inventory"):
        inventory = build_file_inventory(config)
        save_table(inventory, "T_A1_file_inventory.csv", config, logger)
        results["inventory"] = inventory

    with logger.timed("1.3 schema assertions"):
        findings = verify_schemas(config)
        results["schema"] = findings
        for finding in findings:
            print("   ", finding.describe())
        deviations = [f for f in findings if not f.ok]

    with logger.timed("1.4 time alignment verification"):
        alignment = verify_time_alignment(config)
        results["alignment"] = alignment
        print("    verdict:", alignment["verdict"])

    with logger.timed("1.5 household count reconciliation"):
        counts = reconcile_household_counts(config)
        results["household_counts"] = counts
        print(f"    metadata: {counts['n_in_metadata']}, readings: {counts['n_in_hhblock']}, "
              f"both: {counts['n_in_both']}")
        logger.log_result("Household count reconciliation", {
            "Unique LCLid in informations_households.csv": counts["n_in_metadata"],
            "Unique LCLid present across hhblock files": counts["n_in_hhblock"],
            "Present in both": counts["n_in_both"],
            "In metadata but no readings": counts["n_metadata_only"],
            "In readings but no metadata": counts["n_readings_only"],
            "Number of blocks": counts["n_blocks"],
            "Figure stated in the portfolio": counts["portfolio_stated"],
        })

    with logger.timed("1.6 date range"):
        span = observe_date_range(config)
        results["date_range"] = span
        logger.log_result("Observed date range and volume", span)

    with logger.timed("1.7/1.8 ACORN and tariff distributions"):
        acorn = acorn_distribution(config)
        tariff = tariff_distribution(config)
        results["acorn"] = acorn
        results["tariff"] = tariff
        save_table(acorn, "T_A2_acorn_distribution.csv", config, logger)
        save_table(tariff, "T_A3_tariff_distribution.csv", config, logger)
        excluded = int(acorn.loc[~acorn["included_in_stage9"], "n_households"].sum())

    return results
