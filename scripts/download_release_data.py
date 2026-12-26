#!/usr/bin/env python3
"""Download and SHA256-verify DynaOrch Release v1.0.0 data and checkpoint archives.

Pure Python standard library (no third-party dependencies).

Examples:
    python scripts/download_release_data.py --list
    python scripts/download_release_data.py --all
    python scripts/download_release_data.py --parts 01 02 04
    python scripts/download_release_data.py --all --no-extract
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "DATA_MANIFEST.json"
DEFAULT_OUT = ROOT / "release_data"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "DynaOrch-Downloader/1.0"})
    with urllib.request.urlopen(req) as resp, dst.open("wb") as out:
        total = resp.headers.get("Content-Length")
        total_int = int(total) if total and total.isdigit() else None
        done = 0
        while True:
            chunk = resp.read(512 * 1024)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total_int:
                pct = done * 100.0 / total_int
                print(f"\r  Downloading {dst.name}: {pct:5.1f}% ({done/1e6:.2f}/{total_int/1e6:.2f} MB)", end="", flush=True)
            else:
                print(f"\r  Downloading {dst.name}: {done/1e6:.2f} MB", end="", flush=True)
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description="Download DynaOrch v1.0.0 release data archives.")
    parser.add_argument("--list", action="store_true", help="List available release archives and exit.")
    parser.add_argument("--all", action="store_true", help="Download all archives.")
    parser.add_argument("--parts", nargs="+", help="Part prefixes to download (e.g., 01 02 04).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT, help="Destination directory (default: release_data/).")
    parser.add_argument("--no-extract", action="store_true", help="Only download and verify; do not extract.")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assets = manifest["assets"]

    if args.list or (not args.all and not args.parts):
        print(f"DynaOrch Release {manifest['release_tag']} — {len(assets)} data archives:\n")
        for a in assets:
            print(f"  [{a['id']}] {a['filename']}  ({a['size_mb']:.2f} MB)")
            print(f"       Covers: {a['covers']}")
            print(f"       URL:    {a['url']}\n")
        if not args.list:
            print("Pass --all or --parts 01 02 ... to download.")
        return 0

    selected = assets
    if not args.all:
        wanted = {p.zfill(2) for p in args.parts}
        selected = [a for a in assets if a["id"] in wanted or a["filename"] in args.parts]
        if not selected:
            print(f"No archives matched: {args.parts}", file=sys.stderr)
            return 1

    archives_dir = args.output_dir / "archives"
    extracted_dir = args.output_dir / "extracted"
    archives_dir.mkdir(parents=True, exist_ok=True)

    for a in selected:
        dst = archives_dir / a["filename"]
        if dst.exists() and sha256_file(dst) == a["sha256"]:
            print(f"[OK] Cached & verified: {dst.name}")
        else:
            download_file(a["url"], dst)
            got = sha256_file(dst)
            if got != a["sha256"]:
                raise RuntimeError(f"SHA256 mismatch for {dst.name}: expected {a['sha256']}, got {got}")
            print(f"[OK] Verified SHA256: {got[:16]}...")

        if not args.no_extract:
            extracted_dir.mkdir(parents=True, exist_ok=True)
            print(f"  Extracting {dst.name} -> {extracted_dir} ...")
            with tarfile.open(dst, "r:gz") as tf:
                try:
                    tf.extractall(path=str(extracted_dir), filter="data")
                except TypeError:
                    tf.extractall(path=str(extracted_dir))

    print(f"\nDONE: {len(selected)} archive(s) ready in {args.output_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
