"""Data preprocessing and train/val/test split."""

import json
import random
import hashlib
import re
from pathlib import Path
from typing import Dict, List, Any
import pandas as pd
from rich.console import Console

console = Console()

PREPROCESSING_VERSION = "1.0"


def _normalize_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def normalized_content_hash(item: Dict[str, Any]) -> str:
    """Hash semantic sample content while ignoring generated IDs and field order."""
    excluded = {"id", "split", "original_index"}
    normalized: Dict[str, Any] = {}
    for key, value in sorted(item.items()):
        if key in excluded:
            continue
        if isinstance(value, list):
            normalized[key] = sorted(_normalize_text(part) for part in value)
        else:
            normalized[key] = _normalize_text(value)
    payload = json.dumps(normalized, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_disjoint_content(splits: Dict[str, List[Dict[str, Any]]]) -> None:
    """Reject duplicate normalized content across dataset splits."""
    seen: Dict[str, str] = {}
    for split, rows in splits.items():
        for row in rows:
            digest = normalized_content_hash(row)
            previous = seen.get(digest)
            if previous is not None and previous != split:
                raise ValueError(f"content leakage detected between {previous} and {split}")
            seen[digest] = split


BURSTGPT_ALIASES = {
    "timestamp": {"timestamp", "time", "arrival time", "arrival_time"},
    "request_tokens": {
        "request_tokens",
        "prompt tokens",
        "prompt_tokens",
        "input tokens",
        "input_tokens",
    },
    "response_tokens": {
        "response_tokens",
        "completion tokens",
        "completion_tokens",
        "output tokens",
        "output_tokens",
    },
}


def normalize_burstgpt_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Map known BurstGPT column aliases to the canonical trace contract."""
    normalized_names = {column: _normalize_text(column).lower() for column in frame.columns}
    selected: Dict[str, pd.Series] = {}
    for canonical, aliases in BURSTGPT_ALIASES.items():
        source = next(
            (column for column, normalized in normalized_names.items() if normalized in aliases),
            None,
        )
        if source is None:
            raise ValueError(f"BurstGPT trace is missing required column: {canonical}")
        selected[canonical] = pd.to_numeric(frame[source], errors="raise")
    result = pd.DataFrame(selected)
    if (result[["request_tokens", "response_tokens"]] < 0).any().any():
        raise ValueError("BurstGPT token counts must be non-negative")
    return result.sort_values("timestamp", kind="stable").reset_index(drop=True)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_metadata(
    dataset: str,
    source: str,
    revision: str,
    seed: int,
    files: Dict[str, Path],
    row_counts: Dict[str, int],
) -> Dict[str, Any]:
    """Build reproducibility metadata for processed dataset artifacts."""
    return {
        "dataset": dataset,
        "source": source,
        "revision": revision,
        "preprocessing_version": PREPROCESSING_VERSION,
        "seed": seed,
        "files": {
            split: {
                "path": str(path),
                "sha256": _file_sha256(path),
                "row_count": int(row_counts[split]),
            }
            for split, path in files.items()
        },
    }


def stratified_split_gsm8k(data: List[Dict], seed: int = 2026) -> tuple:
    """Split GSM8K into train (90%) and validation (10%)."""
    # Group by difficulty (we'll use answer value modulo for pseudo-stratification)
    random.seed(seed)

    # Simple stratification by answer range
    indices = list(range(len(data)))
    random.shuffle(indices)

    split_point = int(0.9 * len(data))
    train_indices = indices[:split_point]
    val_indices = indices[split_point:]

    train_data = [data[i] for i in train_indices]
    val_data = [data[i] for i in val_indices]

    return train_data, val_data


def preprocess_gsm8k(raw_root: Path, out_root: Path, seed: int) -> None:
    """Preprocess GSM8K."""
    console.print("[bold blue]Preprocessing GSM8K...[/bold blue]")

    raw_dir = raw_root / "gsm8k"
    out_dir = out_root / "gsm8k"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load raw data
    with open(raw_dir / "train.jsonl", "r") as f:
        train_raw = [json.loads(line) for line in f]

    with open(raw_dir / "test.jsonl", "r") as f:
        test_data = [json.loads(line) for line in f]

    # Split train into train + validation
    train_data, val_data = stratified_split_gsm8k(train_raw, seed=seed)

    # Add IDs
    for i, item in enumerate(train_data):
        item["id"] = f"gsm8k_train_{i}"

    for i, item in enumerate(val_data):
        item["id"] = f"gsm8k_val_{i}"

    for i, item in enumerate(test_data):
        item["id"] = f"gsm8k_test_{i}"

    # Save
    with open(out_dir / "train.jsonl", "w") as f:
        for item in train_data:
            f.write(json.dumps(item) + "\n")

    with open(out_dir / "validation.jsonl", "w") as f:
        for item in val_data:
            f.write(json.dumps(item) + "\n")

    with open(out_dir / "test.jsonl", "w") as f:
        for item in test_data:
            f.write(json.dumps(item) + "\n")

    validate_disjoint_content({"train": train_data, "validation": val_data, "test": test_data})

    metadata = {
        "dataset": "gsm8k",
        "train_samples": len(train_data),
        "validation_samples": len(val_data),
        "test_samples": len(test_data),
        "seed": seed,
        "no_leakage": True,
    }

    with open(out_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    console.print(f"[green]✓[/green] GSM8K: {len(train_data)} train, {len(val_data)} val, {len(test_data)} test")


def preprocess_mbpp(raw_root: Path, out_root: Path, seed: int) -> None:
    """Preprocess MBPP."""
    console.print("[bold blue]Preprocessing MBPP...[/bold blue]")

    raw_dir = raw_root / "mbpp"
    out_dir = out_root / "mbpp"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load raw data
    splits = {}
    for split in ["train", "validation", "test", "prompt"]:
        file_path = raw_dir / f"{split}.jsonl"
        if file_path.exists():
            with open(file_path, "r") as f:
                splits[split] = [json.loads(line) for line in f]

    # Add IDs
    for split, data in splits.items():
        for i, item in enumerate(data):
            item["id"] = f"mbpp_{split}_{i}"

    # Save
    for split, data in splits.items():
        with open(out_dir / f"{split}.jsonl", "w") as f:
            for item in data:
                f.write(json.dumps(item) + "\n")

    validate_disjoint_content(splits)

    metadata = {
        "dataset": "mbpp",
        "splits": {k: len(v) for k, v in splits.items()},
        "seed": seed,
        "no_leakage": True,
    }

    with open(out_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    console.print(f"[green]✓[/green] MBPP preprocessed")


def preprocess_burstgpt(raw_root: Path, out_root: Path) -> None:
    """Preprocess BurstGPT trace."""
    console.print("[bold blue]Preprocessing BurstGPT...[/bold blue]")

    raw_file = raw_root / "burstgpt" / "trace.csv"
    out_dir = out_root / "burstgpt"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load trace
    df = pd.read_csv(raw_file)

    df = normalize_burstgpt_frame(df)

    # Save
    df.to_parquet(out_dir / "trace.parquet")

    metadata = {
        "dataset": "burstgpt",
        "total_requests": len(df),
        "duration_seconds": float(df["timestamp"].max() - df["timestamp"].min()),
    }

    with open(out_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    console.print(f"[green]✓[/green] BurstGPT: {len(df)} requests")


def main():
    """Main preprocessing script."""
    import argparse

    parser = argparse.ArgumentParser(description="Preprocess datasets")
    parser.add_argument("--raw-root", type=str, default="data/raw")
    parser.add_argument("--out-root", type=str, default="data/processed")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--write-sha256", action="store_true")

    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    console.print(f"[bold]Preprocessing datasets[/bold]\n")

    try:
        preprocess_gsm8k(raw_root, out_root, args.seed)
        preprocess_mbpp(raw_root, out_root, args.seed)
        preprocess_burstgpt(raw_root, out_root)

        console.print("\n[bold green]✓ All datasets preprocessed successfully![/bold green]")

    except Exception as e:
        console.print(f"\n[bold red]✗ Error: {e}[/bold red]")
        raise


if __name__ == "__main__":
    main()
