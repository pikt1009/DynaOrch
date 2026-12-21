"""Validate artifacts and run a bounded real experiment configuration."""

from __future__ import annotations

import argparse
from pathlib import Path

from run_experiment import main as run_experiment


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--max-samples", type=int, default=16)
    args = parser.parse_args()
    forwarded = ["--config", str(args.config), "--max-samples", str(args.max_samples)]
    if args.validate_only:
        forwarded.append("--validate-only")
    return run_experiment(forwarded)


if __name__ == "__main__":
    raise SystemExit(main())
