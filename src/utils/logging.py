"""Run logging and artifact provenance."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from src.config import REPO_ROOT, Config

# Libraries whose versions materially affect results and are therefore recorded.
TRACKED_LIBRARIES: tuple[str, ...] = (
    "numpy", "pandas", "scipy", "sklearn", "tslearn", "matplotlib", "statsmodels",
)


def git_sha(short: bool = True) -> str:
    """Return the current git commit SHA, or ``"nogit"`` outside a repository."""
    cmd = ["git", "rev-parse", "--short" if short else "HEAD", "HEAD"]
    if not short:
        cmd = ["git", "rev-parse", "HEAD"]
    try:
        result = subprocess.run(
            cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return "nogit"
    if result.returncode != 0:
        return "nogit"
    return result.stdout.strip()


def git_is_dirty() -> bool:
    """True if the working tree has uncommitted changes."""
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT,
            capture_output=True, text=True, timeout=10, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return bool(result.stdout.strip())


def library_versions() -> dict[str, str]:
    """Version string for each tracked library that is importable."""
    versions: dict[str, str] = {"python": platform.python_version()}
    for name in TRACKED_LIBRARIES:
        try:
            module = __import__(name)
        except ImportError:
            versions[name] = "not installed"
        else:
            versions[name] = getattr(module, "__version__", "unknown")
    return versions


class RunLogger:
    """Records provenance for artifacts and appends entries to the methodology log.

    Parameters
    ----------
    config:
        The loaded configuration. Its digest is embedded in every sidecar.
    stage:
        Human-readable stage identifier, e.g. ``"Stage 4"``. Used in log entries
        and in the sidecar so artifacts can be grouped by the stage that made them.
    """

    def __init__(self, config: Config, stage: str) -> None:
        self.config = config
        self.stage = stage
        self._started = time.perf_counter()
        self._versions = library_versions()
        self._sha = git_sha()
        self._dirty = git_is_dirty()

    # -- provenance ---------------------------------------------------------

    def provenance(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        """Assemble the provenance record written alongside an artifact."""
        record: dict[str, Any] = {
            "stage": self.stage,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_sha": self._sha,
            "git_dirty": self._dirty,
            "config_digest": self.config.digest,
            "config_path": str(self.config.path.relative_to(REPO_ROOT)),
            "libraries": self._versions,
            "runtime_seconds_so_far": round(time.perf_counter() - self._started, 3),
            "platform": platform.platform(),
        }
        if extra:
            record.update(extra)
        return record

    def write_sidecar(self, artifact_path: str | Path, extra: dict[str, Any] | None = None) -> Path:
        """Write ``<artifact>.meta.json`` next to a saved artifact."""
        artifact_path = Path(artifact_path)
        sidecar = artifact_path.with_suffix(artifact_path.suffix + ".meta.json")
        payload = self.provenance(extra)
        payload["artifact"] = artifact_path.name
        try:
            payload["artifact_bytes"] = artifact_path.stat().st_size
        except OSError:
            payload["artifact_bytes"] = None
        sidecar.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return sidecar

    # -- methodology log ----------------------------------------------------

    def log_decision(
        self,
        title: str,
        body: str,
        *,
        alternatives: str | None = None,
        justification: str | None = None,
    ) -> None:
        """Append a dated decision entry to ``docs/methodology_log.md``."""
        log_path = self.config.path_for("docs") / "methodology_log.md"
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        parts = [f"\n### {stamp} - {self.stage} - {title}\n", body.strip(), ""]
        if alternatives:
            parts += ["**Alternatives considered:** " + alternatives.strip(), ""]
        if justification:
            parts += ["**Justification:** " + justification.strip(), ""]
        parts += [f"*(git {self._sha}{', dirty tree' if self._dirty else ''}, "
                  f"config {self.config.digest})*", ""]
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write("\n".join(parts) + "\n")

    def log_result(self, title: str, values: dict[str, Any]) -> None:
        """Append a numeric result block to the methodology log as a small table."""
        rows = "\n".join(f"| {k} | {v} |" for k, v in values.items())

    # -- timing -------------------------------------------------------------

    @property
    def elapsed(self) -> float:
        """Seconds since this logger was created."""
        return time.perf_counter() - self._started

    @contextmanager
    def timed(self, label: str) -> Iterator[dict[str, float]]:
        """Time a block and print the result. The dict is filled in on exit."""
        holder: dict[str, float] = {}
        start = time.perf_counter()
        print(f"[{self.stage}] {label} ...", flush=True)
        try:
            yield holder
        finally:
            holder["seconds"] = round(time.perf_counter() - start, 3)
            print(f"[{self.stage}] {label} done in {holder['seconds']:.2f}s", flush=True)


def init_methodology_log(config: Config) -> Path:
    """Create ``docs/methodology_log.md`` with its header if it does not exist."""
    log_path = config.path_for("docs") / "methodology_log.md"
    if log_path.exists():
        return log_path
    header = f"""# Methodology log

Decisions and results recorded by the pipeline stages.

**Project:** {config['project']['dissertation']}
**Student:** {config['project']['student']}
**Dataset:** `{config['project']['dataset_slug']}`

---
"""
    log_path.write_text(header, encoding="utf-8")
    return log_path


def print_environment_banner() -> None:
    """Print the environment summary at the top of a pipeline run."""
    versions = library_versions()
    print("=" * 70)
    print(f"smart-meter-clustering | git {git_sha()}{' (dirty)' if git_is_dirty() else ''}")
    print(f"python {versions['python']} | " + " | ".join(
        f"{k} {v}" for k, v in versions.items() if k != "python"
    ))
    print(f"executable: {sys.executable}")
    print("=" * 70, flush=True)
