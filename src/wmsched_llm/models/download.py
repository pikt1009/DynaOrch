"""Model download and registry."""

import hashlib
import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
from rich.console import Console
import yaml

console = Console()


class ModelRegistry:
    """Model pool registry."""

    def __init__(self, config_path: Path):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

    def get_model_pool(self) -> List[Dict]:
        """Get recommended model pool."""
        return self.config.get("candidates", self.config.get("recommended_model_pool", []))

    def get_candidates(self) -> List[Dict]:
        """Expand every capability level into explicit reference/efficient candidates."""
        candidates: List[Dict] = []
        for level in self.get_model_pool():
            for variant in ("reference", "efficient"):
                spec = level.get(variant)
                if not spec:
                    continue
                if isinstance(spec, str):
                    spec = {"repo_id": spec, "quantization": "fp16"}
                candidates.append({"level": level["level"], "variant": variant, **spec})
        return candidates

    def get_support_models(self) -> Dict:
        """Get support models (embedding, safety)."""
        return self.config.get("support_models", {})


def download_model(model_id: str, out_dir: Path, allow_patterns: List[str] = None) -> Dict:
    """Download model and return metadata."""
    console.print(f"[blue]Downloading {model_id}...[/blue]")

    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    model_info = api.model_info(model_id)

    # Get latest commit SHA
    revision = model_info.sha

    # Download
    local_path = snapshot_download(
        repo_id=model_id,
        revision=revision,
        cache_dir=out_dir / "cache",
        local_dir=out_dir / model_id.replace("/", "--"),
        allow_patterns=allow_patterns or ["*.json", "*.safetensors", "*.model", "*.bin"],
    )

    metadata = {
        "model_id": model_id,
        "revision": revision,
        "local_path": str(local_path),
        "files": list(Path(local_path).rglob("*")),
    }

    console.print(f"[green]✓[/green] {model_id} @ {revision[:8]}")

    return metadata


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _default_resolver(
    repo_id: str, revision: Optional[str], local_root: Path
) -> Tuple[str, Path]:
    from huggingface_hub import HfApi, snapshot_download

    resolved_revision = revision or HfApi().model_info(repo_id).sha
    local_path = Path(
        snapshot_download(
            repo_id=repo_id,
            revision=resolved_revision,
            local_dir=local_root / repo_id.replace("/", "--"),
            allow_patterns=["*.json", "*.safetensors", "*.model", "*.bin"],
        )
    )
    return resolved_revision, local_path


def resolve_registry(
    registry: ModelRegistry,
    out_dir: Path,
    resolver: Callable[[str, Optional[str], Path], Tuple[str, Path]] = _default_resolver,
) -> Dict:
    """Resolve all candidates without substituting missing precision variants."""
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved: List[Dict] = []
    for candidate in registry.get_candidates():
        record = dict(candidate)
        repo_id = candidate["repo_id"]
        try:
            revision, local_path = resolver(repo_id, candidate.get("revision"), out_dir)
            artifacts = {
                str(path.relative_to(local_path)).replace("\\", "/"): _sha256(path)
                for path in sorted(local_path.rglob("*"))
                if path.is_file()
            }
            record.update(
                status="available",
                revision=revision,
                local_path=str(local_path.resolve()),
                artifact_hashes=artifacts,
            )
        except (FileNotFoundError, OSError, ValueError) as exc:
            record.update(
                status="unavailable",
                local_path=None,
                artifact_hashes={},
                error=f"{type(exc).__name__}: {exc}",
            )
        resolved.append(record)
    return {"schema_version": "1.0", "candidates": resolved}


def main():
    """Main model download script."""
    import argparse

    parser = argparse.ArgumentParser(description="Download models")
    parser.add_argument("--config", type=str, default="configs/model_pool.yaml")
    parser.add_argument("--out", type=str, default="models")
    parser.add_argument("--lock", type=str, default="models/model_lock.json")

    args = parser.parse_args()

    config_path = Path(args.config)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not config_path.exists():
        console.print(f"[yellow]Config not found: {config_path}[/yellow]")
        console.print("[yellow]Creating minimal config...[/yellow]")
        minimal_config = {
            "recommended_model_pool": [
                {"level": 0, "reference": "Qwen/Qwen2.5-0.5B"},
                {"level": 1, "reference": "Qwen/Qwen2.5-1.5B"},
            ],
            "support_models": {
                "embedding": "sentence-transformers/all-MiniLM-L6-v2",
            }
        }
        config_path.parent.mkdir(parents=True, exist_ok=True)
        with open(config_path, "w") as f:
            yaml.dump(minimal_config, f)

    registry = ModelRegistry(config_path)

    try:
        lock = resolve_registry(registry, out_dir)

        # Download support models
        lock["support_models"] = {}
        for key, model_id in registry.get_support_models().items():
            metadata = download_model(model_id, out_dir)
            lock["support_models"][key] = metadata

        # Write lock file
        lock_path = Path(args.lock)
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(lock_path, "w") as f:
            json.dump(lock, f, indent=2, default=str)

        console.print(f"\n[bold green]✓ All models downloaded![/bold green]")
        console.print(f"Lock file: {lock_path}")

    except Exception as e:
        console.print(f"\n[bold red]✗ Error: {e}[/bold red]")
        raise


if __name__ == "__main__":
    main()
