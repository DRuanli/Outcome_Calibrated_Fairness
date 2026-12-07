#!/usr/bin/env python3
"""
Download a BRFSS LLCP XPT release from CDC and record provenance.

Writes ``DATA_DIR/LLCP{year}.XPT`` and appends an entry (URL, UTC
download date, file size, SHA-256) to ``DATA_DIR/download_log.json``.
The download date is the data access date reported in the manuscript.

If cdc.gov cannot be reached from the machine, download the zip in a
browser from https://www.cdc.gov/brfss/annual_data/annual_{year}.html,
place it at ``DATA_DIR/LLCP{year}XPT.zip`` and re-run: the script then
only extracts and logs it (``"source": "manual"``).

Usage:
    python 01_download_brfss.py --year 2024 --data-dir ./data
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

URL = "https://www.cdc.gov/brfss/annual_data/{y}/files/LLCP{y}XPT.zip"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def log_entry(data_dir: Path, entry: dict) -> None:
    log = data_dir / "download_log.json"
    items = json.loads(log.read_text()) if log.exists() else []
    items.append(entry)
    log.write_text(json.dumps(items, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    url = URL.format(y=args.year)
    zip_path = data_dir / f"LLCP{args.year}XPT.zip"
    xpt_path = data_dir / f"LLCP{args.year}.XPT"

    source = "manual"
    if args.force or not zip_path.exists():
        print(f"Downloading {url}")
        try:
            req = Request(url, headers={"User-Agent": "Mozilla/5.0 (research download)"})
            with urlopen(req, timeout=600) as resp, open(zip_path, "wb") as out:
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
            source = "script"
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR: download failed ({exc}).\n"
                  f"Download manually from the CDC page and save as {zip_path}.")
            return 1

    with zipfile.ZipFile(zip_path) as zf:
        members = [n for n in zf.namelist() if n.strip().upper().endswith(".XPT")]
        if len(members) != 1:
            print(f"ERROR: expected one XPT in {zip_path}, found {members}")
            return 1
        with zf.open(members[0]) as src, open(xpt_path, "wb") as dst:
            while chunk := src.read(1 << 20):
                dst.write(chunk)

    entry = {
        "dataset": f"BRFSS {args.year} LLCP",
        "url": url,
        "source": source,
        # manual download: the zip's modification time is the access date
        "accessed_utc": (
            datetime.now(timezone.utc) if source == "script"
            else datetime.fromtimestamp(zip_path.stat().st_mtime, timezone.utc)
        ).strftime("%Y-%m-%d"),
        "zip_bytes": zip_path.stat().st_size,
        "zip_sha256": sha256(zip_path),
    }
    log_entry(data_dir, entry)
    print(json.dumps(entry, indent=2))
    print(f"Extracted {xpt_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
