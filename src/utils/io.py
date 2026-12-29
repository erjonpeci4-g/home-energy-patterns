"""Artifact input and output."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import Config
from src.utils.logging import RunLogger


def save_table(
    df: pd.DataFrame,
    name: str,
    config: Config,
    logger: RunLogger,
    *,
    index: bool = False,
    also_markdown: bool = False,
) -> Path:
    """Save a table to ``outputs/tables/<name>`` with its provenance sidecar.

    Parameters
    ----------
    name:
        The Artifact Register filename, including the ``.csv`` suffix, e.g.
        ``"T4_2_preprocessing_waterfall.csv"``. Ad-hoc names are a process defect.
    also_markdown:
        Additionally write a ``.md`` rendering, for tables that are pasted into
        the dissertation as markdown rather than imported as CSV.
    """
    path = config.path_for("tables") / name
    df.to_csv(path, index=index)
    if also_markdown:
        path.with_suffix(".md").write_text(df.to_markdown(index=index), encoding="utf-8")
    logger.write_sidecar(path, {"rows": int(len(df)), "columns": list(map(str, df.columns))})
    return path


def save_matrix(df: pd.DataFrame, name: str, config: Config, logger: RunLogger) -> Path:
    """Save a feature matrix to ``data/processed/<name>.parquet``, indexed by LCLid."""
    if df.index.name != "LCLid":
        raise ValueError(
            f"feature matrix '{name}' must be indexed by LCLid (got index name "
            f"{df.index.name!r}). The unit of analysis is the household."
        )
    if df.index.duplicated().any():
        raise ValueError(f"feature matrix '{name}' has duplicate LCLid values")
    path = config.path_for("processed") / f"{name}.parquet"
    df.to_parquet(path)
    logger.write_sidecar(path, {
        "shape": list(df.shape),
        "n_households": int(len(df)),
        "columns": list(map(str, df.columns))[:80],
        "n_nan": int(df.isna().to_numpy().sum()),
    })
    return path


def load_matrix(name: str, config: Config) -> pd.DataFrame:
    """Load a feature matrix written by :func:`save_matrix`."""
    path = config.path_for("processed") / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run the stage that produces '{name}' first."
        )
    return pd.read_parquet(path)


def save_interim(df: pd.DataFrame, name: str, config: Config) -> Path:
    """Save a per-block intermediate to ``data/interim/``. No sidecar: these are
    reproducible caches, not reportable artifacts.
    """
    path = config.path_for("interim") / f"{name}.parquet"
    df.to_parquet(path)
    return path


def load_interim(name: str, config: Config) -> pd.DataFrame | None:
    """Load a per-block intermediate, or None if it has not been built."""
    path = config.path_for("interim") / f"{name}.parquet"
    return pd.read_parquet(path) if path.exists() else None


def save_labels(
    labels: np.ndarray,
    household_ids: pd.Index,
    name: str,
    config: Config,
    logger: RunLogger,
    *,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save a cluster label array to ``outputs/models/<name>_labels.parquet``."""
    if len(labels) != len(household_ids):
        raise ValueError(
            f"labels ({len(labels)}) and household ids ({len(household_ids)}) differ in length"
        )
    frame = pd.DataFrame({"label": np.asarray(labels)}, index=pd.Index(household_ids, name="LCLid"))
    path = config.path_for("models") / f"{name}_labels.parquet"
    frame.to_parquet(path)
    unique, counts = np.unique(labels, return_counts=True)
    meta = {
        "n_households": int(len(frame)),
        "n_clusters": int(sum(1 for u in unique if u >= 0)),
        "cluster_sizes": {int(u): int(c) for u, c in zip(unique, counts)},
        "n_noise": int(counts[unique == -1].sum()) if -1 in unique else 0,
    }
    if extra:
        meta.update(extra)
    logger.write_sidecar(path, meta)
    return path


def load_labels(name: str, config: Config) -> pd.DataFrame:
    """Load a label frame written by :func:`save_labels`."""
    path = config.path_for("models") / f"{name}_labels.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the clustering stage first.")
    return pd.read_parquet(path)


def save_model(obj: Any, name: str, config: Config, logger: RunLogger) -> Path:
    """Pickle a fitted estimator to ``outputs/models/<name>.pkl`` with a sidecar."""
    path = config.path_for("models") / f"{name}.pkl"
    with path.open("wb") as handle:
        pickle.dump(obj, handle, protocol=pickle.HIGHEST_PROTOCOL)
    logger.write_sidecar(path, {"object_type": type(obj).__name__})
    return path


def load_model(name: str, config: Config) -> Any:
    """Unpickle an estimator saved by :func:`save_model`."""
    path = config.path_for("models") / f"{name}.pkl"
    with path.open("rb") as handle:
        return pickle.load(handle)


def save_json(payload: dict[str, Any], name: str, config: Config, key: str = "models") -> Path:
    """Write a small JSON result blob (metrics, chosen parameters, summaries)."""
    path = config.path_for(key) / name
    path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")
    return path


def load_json(name: str, config: Config, key: str = "models") -> dict[str, Any]:
    """Read a JSON blob written by :func:`save_json`."""
    path = config.path_for(key) / name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found.")
    return json.loads(path.read_text(encoding="utf-8"))


def _json_default(obj: Any) -> Any:
    """Serialise numpy scalars and arrays, which json does not handle natively."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)
