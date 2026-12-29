"""Shared fixtures: synthetic households with hand-calculable expected values."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import load_config

N_SLOTS = 48


@pytest.fixture(scope="session")
def config():
    """The real project configuration. Tests assert against configured thresholds,
    not against literals, so that changing a threshold cannot leave tests passing
    against the old value.
    """
    return load_config()


@pytest.fixture
def flat_profile() -> np.ndarray:
    """A perfectly flat day: 0.5 kWh in every slot, 24 kWh total."""
    return np.full((1, N_SLOTS), 0.5, dtype=np.float32)


@pytest.fixture
def evening_peak_profile() -> np.ndarray:
    """A household with a single sharp evening peak at slot 38 (19:00)."""
    profile = np.full((1, N_SLOTS), 0.2, dtype=np.float32)
    profile[0, 38] += 1.8
    return profile


@pytest.fixture
def two_slot_profile() -> np.ndarray:
    """A profile that is 0 everywhere except slots 0 and 47, each 1.0 kWh."""
    profile = np.zeros((1, N_SLOTS), dtype=np.float32)
    profile[0, 0] = 1.0
    profile[0, 47] = 1.0
    return profile


@pytest.fixture
def synthetic_block() -> pd.DataFrame:
    """A three-household, hand-built hhblock frame covering the Stage 3 filters."""
    slots = [f"hh_{i}" for i in range(N_SLOTS)]
    rows: list[dict] = []

    for day in range(10):
        row = {"LCLid": "HH_GOOD", "day": pd.Timestamp("2013-01-01") + pd.Timedelta(days=day)}
        row.update({slot: 0.5 for slot in slots})
        rows.append(row)

    for day in range(4):
        row = {"LCLid": "HH_GAPPY", "day": pd.Timestamp("2013-01-01") + pd.Timedelta(days=day)}
        row.update({slot: 1.0 for slot in slots})
        for missing in range(10, 15):          # 5 missing -> 43 valid
            row[f"hh_{missing}"] = np.nan
        rows.append(row)

    zero_row = {"LCLid": "HH_BAD", "day": pd.Timestamp("2013-01-01")}
    zero_row.update({slot: 0.0 for slot in slots})
    rows.append(zero_row)

    huge_row = {"LCLid": "HH_BAD", "day": pd.Timestamp("2013-01-02")}
    huge_row.update({slot: 300.0 / N_SLOTS for slot in slots})   # 300 kWh total
    rows.append(huge_row)

    ok_row = {"LCLid": "HH_BAD", "day": pd.Timestamp("2013-01-03")}
    ok_row.update({slot: 0.25 for slot in slots})
    rows.append(ok_row)

    frame = pd.DataFrame(rows)
    return frame[["LCLid", "day"] + slots]
