"""Download the labelled Twitter hate-speech dataset used by the cookbook project.

Source (as linked from the CBSE AI Projects Cookbook, Project 4):
https://github.com/1M1B/AI-Cookbook-Projects/tree/master/Project%204-%20Hate%20Speech%20Detection%20Model

The CSV is the public Davidson et al. (2017) "Hate Speech and Offensive Language
Dataset" (24,783 labelled tweets, classes 0/1/2).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

RAW_URL = (
    "https://raw.githubusercontent.com/1M1B/AI-Cookbook-Projects/master/"
    "Project%204-%20Hate%20Speech%20Detection%20Model/twitter_data.csv"
)
DEFAULT_DEST = Path(__file__).resolve().parent.parent / "data" / "raw" / "twitter_data.csv"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(dest: Path = DEFAULT_DEST, url: str = RAW_URL, force: bool = False) -> Path:
    dest = Path(dest)
    if dest.exists() and not force:
        print(f"Dataset already present: {dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading dataset from {url} ...")
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, open(dest, "wb") as out:
            out.write(resp.read())
    except Exception as exc:  # pragma: no cover - network failure path
        print(f"Download failed: {exc}", file=sys.stderr)
        raise
    print(f"Saved {dest} ({dest.stat().st_size:,} bytes)")
    print(f"SHA-256: {sha256(dest)}")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    download(args.dest, force=args.force)


if __name__ == "__main__":
    main()
