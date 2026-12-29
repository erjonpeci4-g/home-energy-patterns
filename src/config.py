"""Configuration loading, validation and path resolution."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# The repository root is the parent of the directory holding this file.
REPO_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH: Path = REPO_ROOT / "config" / "config.yaml"

# Sections that must exist for the pipeline to be runnable at all. Missing
# sections fail loudly at load time rather than as an AttributeError twenty
# minutes into a streaming aggregation.
REQUIRED_SECTIONS: tuple[str, ...] = (
    "project", "paths", "seeds", "schema", "eda", "preprocessing",
    "features", "representations", "selection", "clustering",
    "internal_validation", "external_validation", "stability",
    "profiling", "secondary", "viz",
)


class ConfigError(RuntimeError):
    """Raised when the configuration file is missing, malformed or incomplete."""


@dataclass(frozen=True)
class Config:
    """A loaded configuration.

    Attributes
    ----------
    data:
        The parsed YAML document.
    path:
        Where it was loaded from.
    digest:
        SHA-256 of the raw file bytes, recorded in every artifact sidecar so a
        result can always be traced back to the exact parameter set that made it.
    """

    data: dict[str, Any]
    path: Path
    digest: str

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def section(self, name: str) -> dict[str, Any]:
        """Return a top-level section, failing with a useful message if absent."""
        try:
            return self.data[name]
        except KeyError as exc:  # pragma: no cover - defensive
            raise ConfigError(f"config section '{name}' is missing from {self.path}") from exc

    # -- path helpers -------------------------------------------------------

    def path_for(self, key: str) -> Path:
        """Resolve a ``paths.<key>`` entry to an absolute path under the repo root."""
        raw = self.section("paths").get(key)
        if raw is None:
            raise ConfigError(f"paths.{key} is not set in {self.path}")
        resolved = Path(raw)
        if not resolved.is_absolute():
            resolved = REPO_ROOT / resolved
        resolved.mkdir(parents=True, exist_ok=True)
        return resolved

    def raw_root(self) -> Path:
        """Locate the downloaded Kaggle archive."""
        env_value = os.environ.get("SMC_RAW_ROOT")
        if not env_value:
            env_value = _read_dotenv_value(REPO_ROOT / ".env", "SMC_RAW_ROOT")
        if not env_value:
            env_value = self.section("paths").get("raw_root")
        if not env_value:
            raise ConfigError(
                "Raw data location is unknown. Run `python -m src.data.download` "
                "first, or set SMC_RAW_ROOT."
            )
        root = Path(env_value)
        if not root.exists():
            raise ConfigError(f"Raw data root does not exist: {root}")
        return root

    # -- mutation -----------------------------------------------------------

    def with_override(self, dotted_key: str, value: Any) -> "Config":
        """Return a copy with one dotted key replaced. Used by sensitivity runs."""
        new_data = json.loads(json.dumps(self.data, default=str))
        node = new_data
        parts = dotted_key.split(".")
        for part in parts[:-1]:
            node = node[part]
        node[parts[-1]] = value
        return Config(data=new_data, path=self.path, digest=self.digest + f"+{dotted_key}={value}")


def _render_scalar(value: Any) -> str:
    """Render a Python scalar as inline YAML, with no document-end marker."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return f'"{value}"'
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_render_scalar(v) for v in value) + "]"
    raise ConfigError(f"cannot write value of type {type(value).__name__} to config.yaml")


def _read_dotenv_value(dotenv_path: Path, key: str) -> str | None:
    """Read a single ``KEY=value`` entry from a .env file, if present."""
    if not dotenv_path.exists():
        return None
    for line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        if name.strip() == key:
            return value.strip().strip('"').strip("'")
    return None


def write_dotenv_value(key: str, value: str, dotenv_path: Path | None = None) -> None:
    """Set (or replace) one entry in the repository ``.env`` file."""
    dotenv_path = dotenv_path or (REPO_ROOT / ".env")
    lines: list[str] = []
    if dotenv_path.exists():
        lines = [
            ln for ln in dotenv_path.read_text(encoding="utf-8").splitlines()
            if not ln.strip().startswith(f"{key}=")
        ]
    lines.append(f'{key}="{value}"')
    dotenv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_config(path: str | Path | None = None) -> Config:
    """Load and validate ``config/config.yaml``.

    Raises
    ------
    ConfigError
        If the file is absent, is not a mapping, or omits a required section.
    """
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    if not cfg_path.exists():
        raise ConfigError(f"config file not found: {cfg_path}")

    raw_bytes = cfg_path.read_bytes()
    parsed = yaml.safe_load(raw_bytes.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ConfigError(f"config file {cfg_path} did not parse to a mapping")

    missing = [s for s in REQUIRED_SECTIONS if s not in parsed]
    if missing:
        raise ConfigError(f"config file {cfg_path} is missing sections: {missing}")

    digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
    return Config(data=parsed, path=cfg_path, digest=digest)


def set_config_value(dotted_key: str, value: Any, path: str | Path | None = None) -> None:
    """Persist a value back into ``config.yaml``."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    parts = dotted_key.split(".")
    lines = cfg_path.read_text(encoding="utf-8").splitlines()

    depth, target_line = 0, None
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        key = stripped.split(":", 1)[0].strip()
        if indent == depth * 2 and key == parts[depth]:
            if depth == len(parts) - 1:
                target_line = idx
                break
            depth += 1

    # Render the scalar by hand rather than via yaml.safe_dump: safe_dump appends
    # a "..." document-end marker for bare scalars, which would terminate the YAML
    # document mid-file and silently discard every section below the edited line.
    rendered = _render_scalar(value)
    if target_line is None:
        raise ConfigError(f"could not locate '{dotted_key}' in {cfg_path} to update it")
    indent_str = " " * (2 * (len(parts) - 1))
    # Preserve any trailing comment on the line being rewritten.
    existing = lines[target_line]
    comment = ""
    if "#" in existing:
        comment = "  " + existing[existing.index("#"):].rstrip()
    lines[target_line] = f"{indent_str}{parts[-1]}: {rendered}{comment}"
    cfg_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
