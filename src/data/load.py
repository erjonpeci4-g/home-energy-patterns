"""Loaders and block iterators for the raw dataset."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from src.config import Config

BLOCK_PATTERN = re.compile(r"block_(\d+)\.csv$", re.IGNORECASE)


@dataclass(frozen=True)
class BlockFile:
    """One ``block_N.csv`` file, with its parsed block number."""

    path: Path
    number: int


def _find_dir(root: Path, name: str) -> Path:
    """Locate a dataset subdirectory, tolerating the archive's nested duplication."""
    matches = [p for p in root.rglob(name) if p.is_dir()]
    if not matches:
        raise FileNotFoundError(f"no directory named '{name}' under {root}")
    with_csv = [p for p in matches if any(p.glob("*.csv"))]
    if not with_csv:
        raise FileNotFoundError(f"directory '{name}' found under {root} but contains no CSVs")
    # Deepest match wins: that is the inner directory in the nested case.
    return max(with_csv, key=lambda p: len(p.parts))


def _find_file(root: Path, name: str) -> Path:
    """Locate a single named CSV anywhere under the dataset root."""
    matches = [p for p in root.rglob(name) if p.is_file()]
    if not matches:
        raise FileNotFoundError(f"no file named '{name}' under {root}")
    return min(matches, key=lambda p: len(p.parts))


def list_blocks(config: Config, dataset: str = "hhblock_dataset") -> list[BlockFile]:
    """Return every ``block_N.csv`` in a dataset directory, ordered by N."""
    directory = _find_dir(config.raw_root(), dataset)
    blocks: list[BlockFile] = []
    for path in directory.glob("*.csv"):
        match = BLOCK_PATTERN.search(path.name)
        if match:
            blocks.append(BlockFile(path=path, number=int(match.group(1))))
    return sorted(blocks, key=lambda b: b.number)


def hh_columns(config: Config) -> list[str]:
    """The 48 half-hourly column names, ``hh_0`` .. ``hh_47``, in slot order."""
    prefix = config.section("schema")["hhblock_columns_prefix"]
    n_slots = config.section("schema")["hhblock_n_slots"]
    return [f"{prefix}{i}" for i in range(n_slots)]


def read_hhblock(path: Path, config: Config) -> pd.DataFrame:
    """Read one hhblock CSV into a typed frame."""
    slots = hh_columns(config)
    dtypes = {col: "float32" for col in slots}
    dtypes["LCLid"] = "string"
    frame = pd.read_csv(path, dtype=dtypes, parse_dates=["day"])
    missing = [c for c in slots if c not in frame.columns]
    if missing:
        raise ValueError(f"{path.name} is missing expected slot columns: {missing[:5]}")
    return frame


def iter_hhblocks(
    config: Config, blocks: list[BlockFile] | None = None
) -> Iterator[tuple[BlockFile, pd.DataFrame]]:
    """Yield ``(block, frame)`` one block at a time, freeing each before the next."""
    for block in (blocks if blocks is not None else list_blocks(config)):
        yield block, read_hhblock(block.path, config)


def read_halfhourly_block(path: Path) -> pd.DataFrame:
    """Read one long-format half-hourly CSV."""
    frame = pd.read_csv(path, dtype={"LCLid": "string"})
    energy_col = [c for c in frame.columns if "energy" in c.lower()]
    if not energy_col:
        raise ValueError(f"{path.name} has no energy column; found {list(frame.columns)}")
    frame = frame.rename(columns={energy_col[0]: "energy_kwh"})
    frame["energy_kwh"] = pd.to_numeric(frame["energy_kwh"], errors="coerce").astype("float32")
    frame["tstp"] = pd.to_datetime(frame["tstp"], errors="coerce")
    return frame


def load_households(config: Config) -> pd.DataFrame:
    """Load ``informations_households.csv``, indexed by LCLid."""
    path = _find_file(config.raw_root(), "informations_households.csv")
    frame = pd.read_csv(path, dtype="string")
    frame = frame.set_index("LCLid")
    for col in ("stdorToU", "Acorn", "Acorn_grouped", "file"):
        if col in frame.columns:
            frame[col] = frame[col].str.strip()
    return frame


def load_weather_daily(config: Config) -> pd.DataFrame:
    """Load daily weather, indexed by date, with a ``temp_mean_c`` column."""
    path = _find_file(config.raw_root(), "weather_daily_darksky.csv")
    frame = pd.read_csv(path)
    frame["date"] = pd.to_datetime(frame["time"], format="mixed", utc=True).dt.tz_localize(None).dt.normalize()
    frame["temp_mean_c"] = (frame["temperatureMax"] + frame["temperatureMin"]) / 2.0
    hdd_base = config.section("features")["thermal"]["hdd_base_c"]
    frame["hdd"] = (hdd_base - frame["temp_mean_c"]).clip(lower=0.0)
    frame = frame.drop_duplicates(subset="date").set_index("date").sort_index()
    return frame


def load_bank_holidays(config: Config) -> pd.DatetimeIndex:
    """Load UK bank holiday dates as a DatetimeIndex."""
    path = _find_file(config.raw_root(), "uk_bank_holidays.csv")
    frame = pd.read_csv(path)
    date_col = frame.columns[0]  # "Bank holidays"
    dates = pd.to_datetime(frame[date_col], format="mixed").dt.normalize()
    return pd.DatetimeIndex(dates.dropna().unique()).sort_values()


def load_acorn_details(config: Config) -> pd.DataFrame | None:
    """Load ``acorn_details.csv`` if present. Optional: used only for narrative."""
    try:
        path = _find_file(config.raw_root(), "acorn_details.csv")
    except FileNotFoundError:
        return None
    return pd.read_csv(path, encoding="latin-1")


def season_of(months: pd.Series, config: Config) -> pd.Series:
    """Map a month number Series to a season name Series."""
    lookup: dict[int, str] = {}
    for season, month_list in config.section("features")["seasons"].items():
        for month in month_list:
            lookup[int(month)] = season
    return months.map(lookup).astype("string")


def profile_matrix(frame: pd.DataFrame, config: Config) -> np.ndarray:
    """Extract the 48 slot columns from an hhblock frame as a float32 array."""
    return frame[hh_columns(config)].to_numpy(dtype=np.float32, copy=False)
