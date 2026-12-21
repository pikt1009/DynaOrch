"""Generate real task outcomes for every model-pool candidate."""

from __future__ import annotations

import argparse
import gc
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import pandas as pd
from tqdm import tqdm

from ..contracts import profiles_from_frame
from ..schemas import CapabilityLevel, LocationType, ModelInstanceSchema, QuantizationType
from ..safety.guard import DockerSandbox
from .generator import GroundTruthGenerator
from .task_evaluators import EVALUATOR_VERSION, evaluate_gsm8k, evaluate_mbpp, extract_python_code


OUTCOME_COLUMNS = [
    "request_id",
    "dataset",
    "split",
    "instance_key",
    "model_id",
    "revision",
    "quantization",
    "task_score",
    "response",
    "input_tokens",
    "output_tokens",
    "inference_latency_ms",
    "cache_key",
    "evaluator_version",
    "evaluated_at",
]


def load_request_ids(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(path)
    request_ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    request_ids = [request_id for request_id in request_ids if request_id]
    if not request_ids:
        raise ValueError(f"Request-id file is empty: {path}")
    if len(set(request_ids)) != len(request_ids):
        raise ValueError(f"Request-id file contains duplicates: {path}")
    return request_ids


def load_jsonl(
    path: Path,
    limit: int | None = None,
    request_ids: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if limit is not None and request_ids is not None:
        raise ValueError("limit and request_ids cannot be used together")
    if request_ids is not None:
        requested = {str(request_id) for request_id in request_ids}
        rows = [row for row in rows if str(row.get("id", "")) in requested]
        found = {str(row.get("id", "")) for row in rows}
        missing = sorted(requested.difference(found))
        if missing:
            preview = missing[:5]
            raise ValueError(f"Requested ids not found in {path}: {preview}")
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        rows = rows[:limit]
    identifiers = [str(row.get("id", "")) for row in rows]
    if not rows or any(not identifier for identifier in identifiers):
        raise ValueError(f"Dataset artifact must contain non-empty id fields: {path}")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError(f"Dataset artifact contains duplicate ids: {path}")
    return rows


def build_task_prompt(dataset: str, sample: Mapping[str, Any]) -> str:
    if dataset == "gsm8k":
        return (
            "Solve the following math problem. Show concise reasoning and end with "
            "'Final answer: <number>'.\n\nProblem:\n"
            f"{sample['question']}"
        )
    if dataset == "mbpp":
        setup = str(sample.get("test_setup_code", "")).strip()
        tests = "\n".join(str(test) for test in sample.get("test_list", []))
        sections = [
            "Write a complete Python solution for the task below. Return only executable "
            "Python code without Markdown fences.",
            f"Task:\n{sample['text']}",
        ]
        if setup:
            sections.append(f"The following setup code is available during evaluation:\n{setup}")
        if tests:
            sections.append(f"Your solution must satisfy these public tests:\n{tests}")
        return "\n\n".join(sections)
    raise ValueError(f"Unsupported outcome dataset: {dataset}")


def score_response(
    dataset: str,
    sample: Mapping[str, Any],
    response: str,
    sandbox: DockerSandbox | None,
) -> float:
    if dataset == "gsm8k":
        return evaluate_gsm8k(response, str(sample["answer"]))
    if dataset == "mbpp":
        if sandbox is None or not sandbox.available:
            raise RuntimeError("Docker is required for MBPP outcome generation")
        setup = str(sample.get("test_setup_code", "")).strip()
        code = extract_python_code(response)
        executable = f"{setup}\n{code}".strip() if setup else code
        return evaluate_mbpp(executable, sample.get("test_list", []), sandbox)
    raise ValueError(f"Unsupported outcome dataset: {dataset}")


def generate_candidate_outcomes(
    *,
    candidate: Mapping[str, Any],
    instance_key: str,
    dataset: str,
    split: str,
    samples: Sequence[Mapping[str, Any]],
    device: str,
    cache_dir: Path,
    existing_keys: set[tuple[str, str]],
    backend_factory: Callable[..., Any],
    sandbox: DockerSandbox | None,
    max_new_tokens: int,
    defer_mbpp_evaluation: bool = False,
    on_row: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Generate and score one candidate while preserving restart keys."""
    print(f"[Outcomes] Loading {instance_key} for {dataset}/{split}")
    backend = backend_factory(
        model_path=str(candidate["local_path"]),
        device=device,
        model_id=str(candidate["repo_id"]),
        revision=str(candidate["revision"]),
        quantization=str(candidate["quantization"]),
    )
    generator = GroundTruthGenerator(
        {instance_key: backend},
        cache_dir=cache_dir,
        evaluator_version=f"{dataset}-{EVALUATOR_VERSION}",
    )
    generated: list[dict[str, Any]] = []
    try:
        for sample in tqdm(samples, desc=f"{dataset}:{candidate['repo_id']}", unit="request"):
            request_id = str(sample["id"])
            key = (request_id, instance_key)
            if key in existing_keys:
                continue
            result = generator.infer(
                instance_key,
                build_task_prompt(dataset, sample),
                max_new_tokens=max_new_tokens,
                temperature=0.0,
            )
            deferred = dataset == "mbpp" and defer_mbpp_evaluation
            row = {
                "request_id": request_id,
                "dataset": dataset,
                "split": split,
                "instance_key": instance_key,
                "model_id": str(candidate["repo_id"]),
                "revision": str(candidate["revision"]),
                "quantization": str(candidate["quantization"]),
                "task_score": (
                    float("nan")
                    if deferred
                    else score_response(dataset, sample, str(result["response"]), sandbox)
                ),
                "response": str(result["response"]),
                "input_tokens": int(result["input_tokens"]),
                "output_tokens": int(result["output_tokens"]),
                "inference_latency_ms": float(result["inference_latency_ms"]),
                "cache_key": str(result["cache_key"]),
                "evaluator_version": "pending-docker" if deferred else EVALUATOR_VERSION,
                "evaluated_at": "" if deferred else datetime.now(timezone.utc).isoformat(),
            }
            generated.append(row)
            existing_keys.add(key)
            if on_row is not None:
                on_row(row)
    finally:
        del generator
        del backend
        gc.collect()
        if device == "cuda":
            import torch

            torch.cuda.empty_cache()
    return generated


def _write_outcomes(rows: Iterable[Mapping[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(list(rows), columns=OUTCOME_COLUMNS)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False)
    temporary.replace(output_path)


def _load_profile_config(path: Path) -> dict[str, Any]:
    import yaml

    if not path.is_file():
        raise FileNotFoundError(path)
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    required = {"model_lock", "hardware_target", "location"}
    missing = required.difference(config)
    if missing:
        raise ValueError(f"Profile config is missing fields: {sorted(missing)}")
    return config


def filter_candidate_records(
    records: Sequence[Mapping[str, Any]], variants: Sequence[str] | None
) -> list[Mapping[str, Any]]:
    if not variants:
        return list(records)
    allowed = {str(variant) for variant in variants}
    selected = [record for record in records if str(record.get("variant", "")) in allowed]
    if not selected:
        raise ValueError(f"No model-pool candidates match variants: {sorted(allowed)}")
    return selected


def _resolve_candidates(
    config: Mapping[str, Any],
    profile_keys: set[str],
    candidate_variants: Sequence[str] | None = None,
) -> list[tuple[dict, str]]:
    lock_path = Path(str(config["model_lock"]))
    if not lock_path.is_file():
        raise FileNotFoundError(lock_path)
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    resolved = []
    unavailable = []
    records = filter_candidate_records(lock.get("candidates", []), candidate_variants)
    for record in records:
        if record.get("status") != "available":
            unavailable.append(record.get("repo_id", "unknown"))
            continue
        instance = ModelInstanceSchema(
            model_id=record["repo_id"],
            capability_level=CapabilityLevel(record["level"]),
            quantization=QuantizationType(record["quantization"]),
            location=LocationType(config["location"]),
            hardware_target=str(config["hardware_target"]),
            revision=record["revision"],
            local_path=Path(record["local_path"]),
            artifact_hashes=record.get("artifact_hashes", {}),
        )
        instance_key = instance.instance_key()
        if instance_key not in profile_keys:
            raise ValueError(f"Candidate has no matching hardware profile: {instance_key}")
        resolved.append((record, instance_key))
    if unavailable:
        raise RuntimeError(f"Model pool contains unavailable candidates: {unavailable}")
    if not resolved:
        raise RuntimeError("Model pool contains no available candidates")
    return resolved


def run_generation(
    args: argparse.Namespace, backend_factory: Callable[..., Any] | None = None
) -> Path:
    config = _load_profile_config(Path(args.config))
    profile_path = Path(args.profiles)
    if not profile_path.is_file():
        raise FileNotFoundError(profile_path)
    profiles = profiles_from_frame(pd.read_parquet(profile_path))
    candidates = _resolve_candidates(
        config,
        {profile.instance_key for profile in profiles},
        getattr(args, "candidate_variants", None),
    )

    output_path = Path(args.out)
    all_rows: list[dict[str, Any]] = []
    if output_path.exists():
        if not args.resume:
            raise FileExistsError(f"Outcome file already exists; pass --resume: {output_path}")
        all_rows = pd.read_parquet(output_path).to_dict(orient="records")
    existing_keys = {
        (str(row["request_id"]), str(row["instance_key"])) for row in all_rows
    }

    datasets = list(dict.fromkeys(args.datasets))
    request_ids_file = getattr(args, "request_ids_file", None)
    selected_request_ids = None
    if request_ids_file:
        if len(datasets) != 1:
            raise ValueError("--request-ids-file requires exactly one dataset")
        if args.limit is not None:
            raise ValueError("--request-ids-file cannot be combined with --limit")
        selected_request_ids = load_request_ids(Path(request_ids_file))
    needs_mbpp_sandbox = "mbpp" in datasets and not args.defer_mbpp_evaluation
    sandbox = DockerSandbox(timeout_sec=args.sandbox_timeout) if needs_mbpp_sandbox else None
    if sandbox is not None and not sandbox.available:
        raise RuntimeError("Docker daemon is required before MBPP outcome generation")
    factory = backend_factory
    if factory is None:
        from ..backends.transformers_backend import TransformersBackend

        factory = TransformersBackend

    pending_since_write = 0

    def checkpoint(row: dict[str, Any]) -> None:
        nonlocal pending_since_write
        all_rows.append(row)
        pending_since_write += 1
        if pending_since_write >= args.checkpoint_every:
            _write_outcomes(all_rows, output_path)
            pending_since_write = 0

    for candidate, instance_key in candidates:
        for dataset in datasets:
            samples = load_jsonl(
                Path(args.data_root) / dataset / f"{args.split}.jsonl",
                limit=args.limit,
                request_ids=selected_request_ids,
            )
            token_budget = (
                args.gsm8k_max_new_tokens
                if dataset == "gsm8k"
                else args.mbpp_max_new_tokens
            )
            generate_candidate_outcomes(
                candidate=candidate,
                instance_key=instance_key,
                dataset=dataset,
                split=args.split,
                samples=samples,
                device=args.device,
                cache_dir=Path(args.cache_dir),
                existing_keys=existing_keys,
                backend_factory=factory,
                sandbox=sandbox,
                max_new_tokens=token_budget,
                defer_mbpp_evaluation=args.defer_mbpp_evaluation,
                on_row=checkpoint,
            )
    _write_outcomes(all_rows, output_path)
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate real GSM8K/MBPP outcomes")
    parser.add_argument("--config", default="configs/profile_rtx5090.yaml")
    parser.add_argument("--profiles", required=True)
    parser.add_argument("--data-root", default="data/processed")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["gsm8k", "mbpp"],
        default=["gsm8k", "mbpp"],
    )
    parser.add_argument("--split", choices=["train", "validation", "test"], default="validation")
    parser.add_argument("--out", required=True)
    parser.add_argument("--cache-dir", default="artifacts/cache/inference")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--candidate-variants",
        nargs="+",
        choices=("reference", "efficient"),
        default=None,
        help="Restrict outcome generation to selected model-pool variants.",
    )
    parser.add_argument(
        "--request-ids-file",
        default=None,
        help="Text file containing one exact processed request id per line.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--sandbox-timeout", type=int, default=30)
    parser.add_argument(
        "--defer-mbpp-evaluation",
        action="store_true",
        help="Generate MBPP responses without executing them; score later on a Docker host.",
    )
    parser.add_argument("--gsm8k-max-new-tokens", type=int, default=512)
    parser.add_argument("--mbpp-max-new-tokens", type=int, default=512)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.checkpoint_every <= 0:
        raise ValueError("checkpoint-every must be positive")
    output = run_generation(args)
    print(f"Saved real outcomes: {output}")


if __name__ == "__main__":
    main()
