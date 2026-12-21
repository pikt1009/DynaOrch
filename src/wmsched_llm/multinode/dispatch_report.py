"""Descriptive seed-level sidecar for historical internal CHECK, never selection.

FIT quality/joint are counts; CHECK quality/joint are rates. Statistics use one
observation per optimization seed, not per repeated request. A single seed has
undefined sample standard deviation (JSON null).
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
import csv
import json
import math
from numbers import Real
from pathlib import Path
import statistics


SCOPE = "historical_internal_check"
TASKS = ("gsm8k", "mbpp")
ARMS = ("quality_first", "warmstart", "policy")
METRICS = ("quality", "joint", "mean_latency_s", "p95_latency_s", "probes")
EXTRA_METRICS = ("occurrences", "unique_requests", "probe_service_s",
    "mean_decision_compute_ms", "switches_from_reference", "switch_count",
    "switch_service_s", "probe_attempts", "probe_wait_s", "decision_compute_s")
NULLABLE = ("mean_decision_compute_ms", "decision_compute_s")
COUNTS = ("occurrences", "unique_requests", "probes", "switches_from_reference",
    "switch_count", "probe_attempts")
DELTAS = tuple(key + "_delta" for key in METRICS[:-1])
ROW_FIELDS = ("method", "training_seed", "scope", "arm", "task", "metric_kind",
    *METRICS, *EXTRA_METRICS, "latency_s", "reward", "probe_s", "quality_rate",
    "quality_target", "quality_shortfall", "quality_delta_vs_warmstart",
    "quality_delta_vs_quality_first")
AGG_FIELDS = ("kind", "method", "comparison", "scope", "arm", "task", "metric",
    "mean", "std", "n")


def _mapping(value, name):
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{name} must be a finite number")
    return value if type(value) in (int, float) else float(value)


def _required(values, keys, name):
    for key in keys:
        if key not in values:
            raise ValueError(f"{name}.{key} is required")
        _number(values[key], f"{name}.{key}")


def _tasks(value, name):
    result = _mapping(value, name)
    if set(result) - set(TASKS):
        raise ValueError(f"{name} contains unexpected tasks")
    return result


def _sequence(values, name):
    if isinstance(values, (str, bytes, Mapping)):
        raise ValueError(f"{name} must be an iterable")
    try:
        return list(values)
    except TypeError as exc:
        raise ValueError(f"{name} must be an iterable") from exc


def _row(method, seed, scope, arm, task):
    return dict.fromkeys(ROW_FIELDS) | dict(method=method, training_seed=seed,
        scope=scope, arm=arm, task=task, metric_kind="counts" if scope == "fit" else "rates")


def _missing(missing, method, seed, scope, arm=None, task=None):
    item = dict(method=method, training_seed=seed, scope=scope)
    if arm is not None:
        item["arm"] = arm
    if task is not None:
        item["task"] = task
    missing.append(item)


def _fit_rows(fit, method, seed, missing):
    fit = _mapping(fit, "fit")
    constraint = None
    if "quality" not in fit:
        _missing(missing, method, seed, "fit", "quality")
    else:
        constraint = _mapping(fit["quality"], "fit.quality")
        constraint = _tasks(constraint.get("per_task"), "fit.quality.per_task")
        for task in TASKS:
            if task not in constraint:
                _missing(missing, method, seed, "fit", "quality", task)
                continue
            values = _mapping(constraint[task], f"fit.quality.{task}")
            _required(values, ("samples", "quality", "target", "shortfall"), f"fit.quality.{task}")
    rows = []
    for arm in ("start", "final"):
        if arm not in fit:
            _missing(missing, method, seed, "fit", arm)
            continue
        values = _mapping(fit[arm], f"fit.{arm}")
        _required(values, ("joint", "reward", "latency_s", "probe_s"), f"fit.{arm}")
        qualities = _tasks(values.get("quality"), f"fit.{arm}.quality")
        qualities = {task: _number(quality, f"fit.{arm}.quality.{task}")
            for task, quality in qualities.items()}
        row = _row(method, seed, "fit", arm, "all")
        row.update({key: _number(values[key], f"fit.{arm}.{key}")
            for key in ("joint", "reward", "latency_s", "probe_s")})
        if set(qualities) == set(TASKS):
            row["quality"] = _number(sum(qualities.values()), f"fit.{arm}.quality total")
        rows.append(row)
        for task in TASKS:
            if task not in qualities:
                _missing(missing, method, seed, "fit", arm, task)
                continue
            row = _row(method, seed, "fit", arm, task)
            row["quality"] = qualities[task]
            if arm == "final" and constraint is not None and task in constraint:
                row.update(quality_rate=_number(constraint[task]["quality"], "FIT quality"),
                    quality_target=_number(constraint[task]["target"], "FIT target"),
                    quality_shortfall=_number(constraint[task]["shortfall"], "FIT shortfall"))
            rows.append(row)
    if "metrics" in fit:
        metrics = _mapping(fit["metrics"], "fit.metrics")
        for row in rows:
            measured = _mapping(metrics[row["arm"]], "fit.metrics arm")
            if row["task"] != "all":
                measured = _mapping(measured["per_task"][row["task"]], "fit.metrics task")
            measured = _check_values(measured, "fit.trace")
            count = measured["occurrences"]
            if abs(measured["quality"] * count - row["quality"]) > 1e-7:
                raise ValueError("FIT trace quality differs from training report")
            row.update(joint=round(measured["joint"] * count), quality_rate=measured["quality"],
                **{key: value for key, value in measured.items() if key not in ("quality", "joint")})
    return rows


def _check_values(value, name):
    values = _mapping(value, name)
    _required(values, METRICS, name)
    for key, value in values.items():
        if key == "per_task":
            continue
        if value is None and key in NULLABLE:
            continue
        number = _number(value, f"{name}.{key}")
        if number < 0 or (key in ("quality", "joint") and number > 1):
            raise ValueError(f"{name}.{key} is outside its metric range")
        if key in COUNTS and number != int(number):
            raise ValueError(f"{name}.{key} must be an integer count")
        if key in ("occurrences", "unique_requests") and number == 0:
            raise ValueError(f"{name}.{key} must be positive")
    if "occurrences" in values:
        for key in COUNTS[1:]:
            if key in values and values[key] > values["occurrences"]:
                raise ValueError(f"{name}.{key} exceeds occurrences")
    return {key: None if values[key] is None else _number(values[key], f"{name}.{key}")
        for key in (*METRICS, *EXTRA_METRICS) if key in values}


def _check_rows(check, method, seed, missing):
    check = _mapping(check, "check")
    metrics = _mapping(check.get("metrics"), "check.metrics")
    if set(metrics) - set(ARMS):
        raise ValueError("check.metrics contains unexpected arms")
    rows = []
    for arm in ARMS:
        if arm not in metrics:
            _missing(missing, method, seed, SCOPE, arm)
            continue
        values = _check_values(metrics[arm], f"check.{arm}")
        row = _row(method, seed, SCOPE, arm, "all")
        row.update(values)
        rows.append(row)
        tasks = _tasks(metrics[arm].get("per_task"), f"check.{arm}.per_task")
        for task in TASKS:
            if task not in tasks:
                _missing(missing, method, seed, SCOPE, arm, task)
                continue
            values = _check_values(tasks[task], f"check.{arm}.{task}")
            row = _row(method, seed, SCOPE, arm, task)
            row.update(values)
            rows.append(row)
    return rows


def _validate_counts(rows):
    """Require the same realized stream size across arms, methods and seeds."""
    groups = defaultdict(dict)
    counts = defaultdict(set)
    for row in rows:
        if row["scope"] != SCOPE:
            continue
        groups[row["method"], row["training_seed"], row["arm"]][row["task"]] = row
        for key in ("occurrences", "unique_requests"):
            if row[key] is not None:
                counts[row["task"], key].add(row[key])
    if any(len(values) > 1 for values in counts.values()):
        raise ValueError("CHECK request counts differ across arms, methods or seeds")
    for tasks in groups.values():
        if set(tasks) != {"all", *TASKS}:
            continue
        for key in ("occurrences", "unique_requests"):
            if all(tasks[task][key] is not None for task in ("all", *TASKS)):
                if tasks["all"][key] != sum(tasks[task][key] for task in TASKS):
                    raise ValueError(f"CHECK {key} does not equal its per-task total")


def _stats(values):
    return dict(mean=statistics.mean(values),
        std=statistics.stdev(values) if len(values) > 1 else None, n=len(values))


def summarize(records, seeds, methods=("exact", "legacy")):
    """Validate and summarize all requested jobs; partial input has no aggregates.

    Missing jobs, FIT/CHECK stages, arms, or task entries are listed in `missing`.
    Invalid structures, missing scalar metrics, unexpected identities, duplicate
    jobs and nonfinite measurements raise ValueError even in a partial batch.
    """
    seeds, methods = _sequence(seeds, "seeds"), _sequence(methods, "methods")
    if (not seeds or any(type(seed) is not int for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Expected distinct integer training seeds")
    if (not methods or any(method not in ("exact", "legacy") for method in methods)
            or len(set(methods)) != len(methods)):
        raise ValueError("Expected distinct exact/legacy methods")
    indexed = {}
    for record in _sequence(records, "records"):
        record = _mapping(record, "record")
        method, seed = record.get("method"), record.get("training_seed")
        if method not in methods or type(seed) is not int or seed not in seeds:
            raise ValueError("Record has an unexpected method or training_seed")
        key = (method, seed)
        if key in indexed:
            raise ValueError(f"Duplicate method/seed: {key}")
        indexed[key] = record

    rows, missing = [], []
    for method in methods:
        for seed in seeds:
            record = indexed.get((method, seed))
            if record is None:
                _missing(missing, method, seed, "job")
                continue
            for stage, builder in (("fit", _fit_rows), ("check", _check_rows)):
                if stage not in record:
                    _missing(missing, method, seed, "fit" if stage == "fit" else SCOPE)
                else:
                    rows.extend(builder(record[stage], method, seed, missing))

    _validate_counts(rows)
    lookup = {(r["method"], r["training_seed"], r["arm"], r["task"]): r
        for r in rows if r["scope"] == SCOPE}
    deficits = []
    for row in rows:
        if row["scope"] != SCOPE or row["arm"] != "policy":
            continue
        for reference in ("warmstart", "quality_first"):
            baseline = lookup.get((row["method"], row["training_seed"], reference, row["task"]))
            if baseline is None:
                continue
            delta = row["quality"] - baseline["quality"]
            row["quality_delta_vs_" + reference] = delta
            if row["task"] != "all" and delta < 0:
                deficits.append(dict(method=row["method"], training_seed=row["training_seed"],
                    scope=SCOPE, task=row["task"], reference=reference, quality_delta=delta))

    report = dict(complete=not missing, missing=missing, scope=SCOPE, seeds=seeds,
        methods=methods, rows=rows, aggregates=[], paired=[], paired_aggregates=[],
        quality_deficits=deficits, paper_qualified=False,
        limitations=["Historical 140-request internal CHECK; historically exposed frozen upstream",
            "Descriptive optimization-seed variation, not independent repeated-request evidence",
            "No best-seed selection, p-values, fresh-blind or generalized paper claims"])
    if missing:
        return report

    grouped = defaultdict(list)
    for row in rows:
        if row["scope"] == SCOPE:
            grouped[row["method"], row["arm"], row["task"]].append(row)
    for (method, arm, task), group in grouped.items():
        for metric in (*METRICS, *EXTRA_METRICS,
                "quality_delta_vs_warmstart", "quality_delta_vs_quality_first"):
            values = [row[metric] for row in group]
            if any(value is None for value in values):
                continue
            report["aggregates"].append(dict(kind="method", method=method, scope=SCOPE,
                arm=arm, task=task, metric=metric, **_stats(values)))

    if "exact" in methods and "legacy" in methods:
        for seed in seeds:
            for task in ("all", *TASKS):
                exact, legacy = (lookup[method, seed, "policy", task] for method in ("exact", "legacy"))
                deltas = {key + "_delta": exact[key] - legacy[key] for key in METRICS[:-1]}
                report["paired"].append(dict(comparison="exact-minus-legacy", scope=SCOPE,
                    training_seed=seed, task=task, **deltas))
        for task in ("all", *TASKS):
            for metric in DELTAS:
                values = [row[metric] for row in report["paired"] if row["task"] == task]
                report["paired_aggregates"].append(dict(kind="paired", comparison="exact-minus-legacy",
                    scope=SCOPE, arm="policy", task=task, metric=metric, **_stats(values)))
    report["quality_preserved"] = not deficits
    return report


def write_report(report, out_dir):
    """Write structured JSON and flat CSVs, retaining headers for partial reports."""
    serialized = json.dumps(report, indent=2, allow_nan=False)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(serialized + "\n", encoding="utf-8")
    tables = (("summary.csv", ROW_FIELDS, report["rows"]),
        ("aggregates.csv", AGG_FIELDS, report["aggregates"] + report["paired_aggregates"]))
    for name, fields, rows in tables:
        with (out_dir / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
