"""Generate resumable short-prefix probe artifacts for Stage-2 difficulty."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from tqdm import tqdm

from ..evaluation.generate_outcomes import build_task_prompt


PROBE_COLUMNS = [
    "dataset", "split", "request_id", "probe_prefix", "input_tokens",
    "output_tokens", "probe_latency_ms", "mean_normalized_entropy",
    "mean_confidence", "probe_model_id", "probe_revision", "protocol_hash",
    "cache_key",
]
PROBE_KEY = ["dataset", "split", "request_id", "protocol_hash"]


@dataclass(frozen=True)
class ProbeProtocol:
    model_id: str
    revision: str
    max_new_tokens: int = 20
    temperature: float = 0.0

    def __post_init__(self) -> None:
        if not self.model_id or not self.revision:
            raise ValueError("probe model id and revision must be non-empty")
        if self.max_new_tokens <= 0:
            raise ValueError("probe max_new_tokens must be positive")
        if self.temperature != 0.0:
            raise ValueError("Stage-2 probe protocol requires greedy temperature zero")

    def protocol_hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_probe_frame(frame: pd.DataFrame, protocol: ProbeProtocol) -> None:
    missing = set(PROBE_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"Probe artifact is missing columns: {sorted(missing)}")
    if frame.duplicated(PROBE_KEY).any():
        raise ValueError("Probe artifact contains duplicate request keys")
    expected_hash = protocol.protocol_hash()
    if set(frame["protocol_hash"].astype(str)).difference({expected_hash}):
        raise ValueError("Probe artifact protocol does not match the requested protocol")
    if set(frame["probe_model_id"].astype(str)).difference({protocol.model_id}):
        raise ValueError("Probe artifact model id does not match the requested protocol")
    if set(frame["probe_revision"].astype(str)).difference({protocol.revision}):
        raise ValueError("Probe artifact revision does not match the requested protocol")
    numeric = [
        "input_tokens", "output_tokens", "probe_latency_ms",
        "mean_normalized_entropy", "mean_confidence",
    ]
    values = frame[numeric].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("Probe artifact numeric statistics must be finite")
    if (values[["input_tokens", "output_tokens", "probe_latency_ms"]] < 0).any().any():
        raise ValueError("Probe token counts and latency must be non-negative")
    for column in ("mean_normalized_entropy", "mean_confidence"):
        if ((values[column] < 0) | (values[column] > 1)).any():
            raise ValueError(f"Probe {column} must lie in [0, 1]")


def _load_processed(data_root: Path, dataset: str, split: str) -> dict[str, dict]:
    path = data_root / dataset / f"{split}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(path)
    records: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sample = json.loads(line)
        request_id = str(sample.get("id", ""))
        if not request_id or request_id in records:
            raise ValueError(f"Processed split has empty or duplicate ids: {path}")
        records[request_id] = sample
    return records


def generate_probe_rows(
    *,
    labels: pd.DataFrame,
    data_root: Path,
    protocol: ProbeProtocol,
    backend: Any,
    existing_keys: set[tuple[str, str, str, str]],
    on_row=None,
) -> list[dict[str, Any]]:
    required = {"dataset", "split", "request_id"}
    missing = required.difference(labels.columns)
    if missing:
        raise ValueError(f"Probe labels are missing columns: {sorted(missing)}")
    if labels.duplicated(["dataset", "split", "request_id"]).any():
        raise ValueError("Probe labels contain duplicate request keys")
    cache: dict[tuple[str, str], dict[str, dict]] = {}
    rows: list[dict[str, Any]] = []
    protocol_hash = protocol.protocol_hash()
    for record in tqdm(labels.to_dict("records"), desc="Generating probes", unit="request"):
        dataset = str(record["dataset"])
        split = str(record["split"])
        request_id = str(record["request_id"])
        key = (dataset, split, request_id, protocol_hash)
        if key in existing_keys:
            continue
        split_key = (dataset, split)
        if split_key not in cache:
            cache[split_key] = _load_processed(data_root, dataset, split)
        sample = cache[split_key].get(request_id)
        if sample is None:
            raise ValueError(f"Probe label has no processed request: {key[:3]}")
        prompt = build_task_prompt(dataset, sample)
        result = backend.probe(prompt, max_new_tokens=protocol.max_new_tokens)
        cache_payload = f"{protocol_hash}\0{dataset}\0{split}\0{request_id}\0{prompt}"
        row = {
            "dataset": dataset,
            "split": split,
            "request_id": request_id,
            "probe_prefix": str(result["response"]),
            "input_tokens": int(result["input_tokens"]),
            "output_tokens": int(result["output_tokens"]),
            "probe_latency_ms": float(result["inference_latency_ms"]),
            "mean_normalized_entropy": float(result["mean_normalized_entropy"]),
            "mean_confidence": float(result["mean_confidence"]),
            "probe_model_id": protocol.model_id,
            "probe_revision": protocol.revision,
            "protocol_hash": protocol_hash,
            "cache_key": hashlib.sha256(cache_payload.encode("utf-8")).hexdigest(),
        }
        validate_probe_frame(pd.DataFrame([row]), protocol)
        rows.append(row)
        existing_keys.add(key)
        if on_row is not None:
            on_row(row)
    return rows


def _write_atomic(rows: list[Mapping[str, Any]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows, columns=PROBE_COLUMNS)
    temporary = output.with_suffix(output.suffix + ".tmp")
    frame.to_parquet(temporary, index=False)
    temporary.replace(output)


def _resolve_reference(model_lock: Path) -> dict[str, Any]:
    if not model_lock.is_file():
        raise FileNotFoundError(model_lock)
    lock = json.loads(model_lock.read_text(encoding="utf-8"))
    candidates = [
        item for item in lock.get("candidates", [])
        if int(item.get("level", -1)) == 0
        and item.get("variant") == "reference"
        and item.get("status") == "available"
    ]
    if len(candidates) != 1:
        raise ValueError("Model lock must contain exactly one available level-0 reference")
    return candidates[0]


def run(args: argparse.Namespace, backend_factory=None) -> Path:
    labels_path = Path(args.labels)
    checkpoint_path = Path(args.checkpoint)
    for path in (labels_path, checkpoint_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    labels = pd.read_parquet(labels_path)
    reference = _resolve_reference(Path(args.model_lock))
    protocol = ProbeProtocol(
        model_id=str(reference["repo_id"]),
        revision=str(reference["revision"]),
        max_new_tokens=args.max_new_tokens,
        temperature=0.0,
    )
    output = Path(args.out)
    rows: list[dict[str, Any]] = []
    if output.exists():
        if not args.resume:
            raise FileExistsError(f"Probe artifact exists; pass --resume: {output}")
        frame = pd.read_parquet(output)
        validate_probe_frame(frame, protocol)
        rows = frame.to_dict("records")
    existing = {tuple(str(row[column]) for column in PROBE_KEY) for row in rows}
    if backend_factory is None:
        from ..backends.transformers_backend import TransformersBackend
        backend_factory = TransformersBackend
    backend = backend_factory(
        model_path=str(reference["local_path"]),
        device=args.device,
        model_id=protocol.model_id,
        revision=protocol.revision,
        quantization=str(reference["quantization"]),
    )
    pending = 0

    def checkpoint(row: dict[str, Any]) -> None:
        nonlocal pending
        rows.append(row)
        pending += 1
        if pending >= args.checkpoint_every:
            _write_atomic(rows, output)
            pending = 0

    try:
        generate_probe_rows(
            labels=labels,
            data_root=Path(args.data_root),
            protocol=protocol,
            backend=backend,
            existing_keys=existing,
            on_row=checkpoint,
        )
    finally:
        del backend
        gc.collect()
    _write_atomic(rows, output)
    validate_probe_frame(pd.read_parquet(output), protocol)
    manifest = {
        "schema_version": "1.0",
        "protocol": asdict(protocol),
        "protocol_hash": protocol.protocol_hash(),
        "row_count": len(rows),
        "inputs": [
            {"path": str(labels_path), "sha256": _sha256(labels_path)},
            {"path": str(checkpoint_path), "sha256": _sha256(checkpoint_path)},
            {"path": str(Path(args.model_lock)), "sha256": _sha256(Path(args.model_lock))},
        ],
    }
    output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate Stage-2 probe artifacts")
    parser.add_argument("--labels", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model-lock", default="models/model_lock.json")
    parser.add_argument("--data-root", default="data/processed")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--max-new-tokens", type=int, default=20)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", required=True)
    return parser


def main() -> None:
    output = run(build_parser().parse_args())
    print(f"Saved probe artifact: {output}")


if __name__ == "__main__":
    main()
