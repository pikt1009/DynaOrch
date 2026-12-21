"""Data download utilities."""

import os
import json
import hashlib
from pathlib import Path
from typing import Dict, Any
import requests
from datasets import load_dataset
from rich.console import Console
from rich.progress import track

console = Console()


def compute_sha256(file_path: Path) -> str:
    """Compute SHA256 hash of a file."""
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


def download_gsm8k(root: Path) -> None:
    """Download GSM8K dataset."""
    console.print("[bold blue]Downloading GSM8K...[/bold blue]")
    dataset = load_dataset("openai/gsm8k", "main", trust_remote_code=True)

    out_dir = root / "gsm8k"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save train and test
    dataset["train"].to_json(out_dir / "train.jsonl")
    dataset["test"].to_json(out_dir / "test.jsonl")

    # Compute hashes
    train_hash = compute_sha256(out_dir / "train.jsonl")
    test_hash = compute_sha256(out_dir / "test.jsonl")

    metadata = {
        "dataset": "gsm8k",
        "source": "openai/gsm8k",
        "config": "main",
        "train_samples": len(dataset["train"]),
        "test_samples": len(dataset["test"]),
        "train_sha256": train_hash,
        "test_sha256": test_hash,
    }

    with open(out_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    console.print(f"[green]✓[/green] GSM8K: {len(dataset['train'])} train, {len(dataset['test'])} test")


def download_mbpp(root: Path) -> None:
    """Download MBPP dataset."""
    console.print("[bold blue]Downloading MBPP...[/bold blue]")
    dataset = load_dataset("google-research-datasets/mbpp", "full", trust_remote_code=True)

    out_dir = root / "mbpp"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save all splits
    if "train" in dataset:
        dataset["train"].to_json(out_dir / "train.jsonl")
    if "validation" in dataset:
        dataset["validation"].to_json(out_dir / "validation.jsonl")
    if "test" in dataset:
        dataset["test"].to_json(out_dir / "test.jsonl")
    if "prompt" in dataset:
        dataset["prompt"].to_json(out_dir / "prompt.jsonl")

    hashes = {}
    for split in ["train", "validation", "test", "prompt"]:
        file_path = out_dir / f"{split}.jsonl"
        if file_path.exists():
            hashes[f"{split}_sha256"] = compute_sha256(file_path)

    metadata = {
        "dataset": "mbpp",
        "source": "google-research-datasets/mbpp",
        "config": "full",
        **hashes,
    }

    with open(out_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    console.print(f"[green]✓[/green] MBPP downloaded")


def download_xstest(root: Path) -> None:
    """Download XSTest dataset."""
    console.print("[bold blue]Downloading XSTest...[/bold blue]")
    dataset = load_dataset("walledai/XSTest", trust_remote_code=True)

    out_dir = root / "xstest"
    out_dir.mkdir(parents=True, exist_ok=True)

    # XSTest typically has a single split
    split_name = list(dataset.keys())[0]
    dataset[split_name].to_json(out_dir / f"{split_name}.jsonl")

    file_hash = compute_sha256(out_dir / f"{split_name}.jsonl")

    metadata = {
        "dataset": "xstest",
        "source": "walledai/XSTest",
        "split": split_name,
        "samples": len(dataset[split_name]),
        "sha256": file_hash,
    }

    with open(out_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    console.print(f"[green]✓[/green] XSTest: {len(dataset[split_name])} samples")


def download_burstgpt(root: Path) -> None:
    """Download BurstGPT trace."""
    console.print("[bold blue]Downloading BurstGPT trace...[/bold blue]")

    url = "https://raw.githubusercontent.com/HPMLL/BurstGPT/main/data/burstgpt_v2_trace.csv"

    out_dir = root / "burstgpt"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_file = out_dir / "trace.csv"

    # Download
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()

    with open(out_file, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)

    file_hash = compute_sha256(out_file)

    metadata = {
        "dataset": "burstgpt",
        "source": "https://github.com/HPMLL/BurstGPT",
        "version": "v2.0",
        "sha256": file_hash,
    }

    with open(out_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    console.print(f"[green]✓[/green] BurstGPT trace downloaded")


def main():
    """Main download script."""
    import argparse

    parser = argparse.ArgumentParser(description="Download datasets for WMSched-LLM")
    parser.add_argument("--datasets", nargs="+", default=["gsm8k", "mbpp", "xstest", "burstgpt"],
                        choices=["gsm8k", "mbpp", "xstest", "burstgpt", "all"])
    parser.add_argument("--root", type=str, default="data/raw", help="Output root directory")

    args = parser.parse_args()

    if "all" in args.datasets:
        args.datasets = ["gsm8k", "mbpp", "xstest", "burstgpt"]

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)

    console.print(f"[bold]Downloading datasets to: {root.absolute()}[/bold]\n")

    try:
        if "gsm8k" in args.datasets:
            download_gsm8k(root)

        if "mbpp" in args.datasets:
            download_mbpp(root)

        if "xstest" in args.datasets:
            download_xstest(root)

        if "burstgpt" in args.datasets:
            download_burstgpt(root)

        console.print("\n[bold green]✓ All datasets downloaded successfully![/bold green]")

    except Exception as e:
        console.print(f"\n[bold red]✗ Error: {e}[/bold red]")
        raise


if __name__ == "__main__":
    main()
