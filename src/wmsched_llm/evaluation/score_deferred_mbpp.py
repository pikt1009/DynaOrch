"""Score deferred MBPP responses inside the project Docker sandbox."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from ..safety.guard import DockerSandbox
from .generate_outcomes import OUTCOME_COLUMNS, load_jsonl
from .task_evaluators import EVALUATOR_VERSION, evaluate_mbpp, extract_python_code


def _write_frame(frame: pd.DataFrame, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    frame.loc[:, OUTCOME_COLUMNS].to_parquet(temporary, index=False)
    temporary.replace(output)


def score(args: argparse.Namespace) -> Path:
    input_path = Path(args.input)
    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    raw = pd.read_parquet(input_path)
    missing = set(OUTCOME_COLUMNS).difference(raw.columns)
    if missing:
        raise ValueError(f"Deferred outcome file is missing columns: {sorted(missing)}")
    if raw.empty or set(raw["dataset"].astype(str)) != {"mbpp"}:
        raise ValueError("Input must contain deferred MBPP outcomes only")
    if raw.duplicated(["request_id", "instance_key"]).any():
        raise ValueError("Deferred outcome file contains duplicate request/instance rows")

    sample_path = Path(args.data_root) / "mbpp" / f"{args.split}.jsonl"
    samples = {str(row["id"]): row for row in load_jsonl(sample_path)}
    unknown = sorted(set(raw["request_id"].astype(str)).difference(samples))
    if unknown:
        raise ValueError(f"Deferred outcomes contain unknown request ids: {unknown[:5]}")

    sandbox = DockerSandbox(timeout_sec=args.sandbox_timeout)
    if not sandbox.available:
        raise RuntimeError("A reachable Docker daemon is required for deferred MBPP scoring")

    output = Path(args.out)
    completed = pd.DataFrame(columns=OUTCOME_COLUMNS)
    if output.exists():
        if not args.resume:
            raise FileExistsError(f"Scored output already exists; pass --resume: {output}")
        completed = pd.read_parquet(output).loc[:, OUTCOME_COLUMNS]

    completed_keys = set(
        zip(completed["request_id"].astype(str), completed["instance_key"].astype(str))
    )
    rows = completed.to_dict(orient="records")
    pending_since_write = 0

    for record in tqdm(raw.to_dict(orient="records"), desc="Scoring MBPP", unit="response"):
        key = (str(record["request_id"]), str(record["instance_key"]))
        if key in completed_keys:
            continue
        sample = samples[key[0]]
        setup = str(sample.get("test_setup_code", "")).strip()
        code = extract_python_code(str(record["response"]))
        executable = f"{setup}\n{code}".strip() if setup else code
        record["task_score"] = evaluate_mbpp(
            executable,
            sample.get("test_list", []),
            sandbox,
        )
        record["evaluator_version"] = EVALUATOR_VERSION
        record["evaluated_at"] = datetime.now(timezone.utc).isoformat()
        rows.append(record)
        completed_keys.add(key)
        pending_since_write += 1
        if pending_since_write >= args.checkpoint_every:
            _write_frame(pd.DataFrame(rows), output)
            pending_since_write = 0

    result = pd.DataFrame(rows)
    if len(result) != len(raw):
        raise RuntimeError(f"Scored row count {len(result)} does not match input {len(raw)}")
    if result["task_score"].isna().any():
        raise RuntimeError("Scored output still contains missing task scores")
    _write_frame(result, output)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score deferred MBPP outcomes with Docker")
    parser.add_argument("--input", required=True)
    parser.add_argument("--data-root", default="data/processed")
    parser.add_argument("--split", choices=["train", "validation", "test"], default="validation")
    parser.add_argument("--out", required=True)
    parser.add_argument("--sandbox-timeout", type=int, default=30)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--resume", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.checkpoint_every <= 0:
        raise ValueError("checkpoint-every must be positive")
    output = score(args)
    print(f"Saved scored MBPP outcomes: {output}")


if __name__ == "__main__":
    main()
