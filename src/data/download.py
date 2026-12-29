"""Dataset acquisition."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import Config, load_config, write_dotenv_value

# Directory names the Kaggle archive is expected to contain. Used only to detect
# the nesting problem described below - never to assume a layout.
EXPECTED_MEMBERS: tuple[str, ...] = (
    "hhblock_dataset", "halfhourly_dataset", "daily_dataset",
    "informations_households.csv", "weather_daily_darksky.csv",
)


def resolve_dataset_root(downloaded: Path) -> Path:
    """Find the directory that actually holds the dataset members."""
    candidate = downloaded
    for _ in range(4):
        names = {p.name for p in candidate.iterdir()} if candidate.is_dir() else set()
        if any(member in names for member in EXPECTED_MEMBERS):
            return candidate
        subdirs = [p for p in candidate.iterdir() if p.is_dir()] if candidate.is_dir() else []
        if len(subdirs) != 1:
            break
        candidate = subdirs[0]
    return downloaded


def download(config: Config, force: bool = False) -> Path:
    """Download the dataset if absent and persist its location.

    Parameters
    ----------
    force:
        Re-resolve the path even if ``SMC_RAW_ROOT`` is already set.

    Returns
    -------
    Path
        The directory holding the dataset members.
    """
    if not force:
        try:
            existing = config.raw_root()
        except Exception:  # noqa: BLE001 - any resolution failure means "download it"
            pass
        else:
            print(f"Raw data already available at: {existing}")
            return existing

    import kagglehub  # imported lazily so the rest of the pipeline needs no network stack

    slug = config["project"]["dataset_slug"]
    print(f"Downloading {slug} via kagglehub (about 1 GB, cached after the first run) ...")
    downloaded = Path(kagglehub.dataset_download(slug))
    root = resolve_dataset_root(downloaded)

    if root != downloaded:
        print(f"Archive nesting detected: descended from {downloaded} to {root}")

    write_dotenv_value("SMC_RAW_ROOT", str(root))
    print(f"Raw data root: {root}")
    print("Written to .env as SMC_RAW_ROOT (gitignored).")
    return root


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the London Smart Meters dataset.")
    parser.add_argument("--config", default=None, help="path to config.yaml")
    parser.add_argument("--force", action="store_true", help="re-resolve even if already set")
    args = parser.parse_args()
    download(load_config(args.config), force=args.force)


if __name__ == "__main__":
    main()
