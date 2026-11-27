from __future__ import annotations

import argparse
import shutil
import urllib.request
from pathlib import Path

from common import RAW_DIR, ensure_dirs


URLS = {
    "nrsa2324_physicalhabitat_metrics.csv": "https://www.epa.gov/system/files/other-files/2026-06/nrsa2324_physicalhabitat_metrics.csv",
    "nrsa2324_siteinfo.csv": "https://www.epa.gov/system/files/other-files/2026-06/nrsa2324_siteinfo.csv",
    "nrsa2324_physicalhabitat_metrics_metadata.csv": "https://www.epa.gov/system/files/other-files/2026-06/nrsa2324_physicalhabitat_metrics_metadata.csv",
}


def download_file(url: str, destination: Path, force: bool = False) -> str:
    if destination.exists() and destination.stat().st_size > 0 and not force:
        return "kept_existing"
    temporary = destination.with_suffix(destination.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as response, temporary.open("wb") as output:
        shutil.copyfileobj(response, output)
    if temporary.stat().st_size == 0:
        raise RuntimeError(f"Downloaded an empty file: {url}")
    temporary.replace(destination)
    return "downloaded"


def main(force: bool = False) -> None:
    ensure_dirs()
    for filename, url in URLS.items():
        status = download_file(url, RAW_DIR / filename, force=force)
        print(f"{status}: {filename}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download the three official EPA NRSA 2023-2024 CSV files.")
    parser.add_argument("--force", action="store_true", help="Replace existing raw files.")
    args = parser.parse_args()
    main(force=args.force)

