"""Synthetic-only checks for bounded, seed-level dispatch reporting."""
import copy
import csv
import importlib
import json
import math

import pytest


def api():
    return importlib.import_module("wmsched_llm.multinode.dispatch_report")


def describe(quality=.75, joint=.5, latency=10.):
    task = dict(occurrences=100, unique_requests=10, quality=quality, joint=joint,
        mean_latency_s=latency, p95_latency_s=latency + 2, probes=4,
        probe_service_s=1., mean_decision_compute_ms=None,
        switches_from_reference=0)
    return dict(task, occurrences=200, unique_requests=20, probes=8,
        switch_count=0, switch_service_s=0., probe_attempts=8, probe_wait_s=0.,
        decision_compute_s=None, per_task={"gsm8k": dict(task), "mbpp": dict(task)})


def record(method="exact", seed=2026, quality=.75, joint=.5, latency=10.):
    outcome = dict(joint=100, quality={"gsm8k": 75, "mbpp": 75}, reward=3.,
        latency_s=2000., probe_s=2.)
    constraint = dict(protocol="per_task_quality_lagrangian_v1", satisfied=True,
        per_task={task: dict(samples=100, quality=.75, target=.75, shortfall=0.,
            satisfied=True) for task in ("gsm8k", "mbpp")})
    return dict(method=method, training_seed=seed,
        fit=dict(start=copy.deepcopy(outcome), final=copy.deepcopy(outcome),
            quality=constraint, paper_qualified=False),
        check=dict(metrics=dict(quality_first=describe(), warmstart=describe(),
            policy=describe(quality, joint, latency)), paper_qualified=False))


def records():
    return [record("exact", 2026, .7, .6, 9.), record("legacy", 2026, .6, .4, 12.),
        record("exact", 2027, .9, .8, 7.), record("legacy", 2027, .6, .5, 10.)]


def find(rows, **keys):
    matches = [row for row in rows if all(row[k] == v for k, v in keys.items())]
    assert len(matches) == 1
    return matches[0]


def test_complete_rows_keep_all_seeds_scopes_arms_and_tasks_without_mutation():
    source = records()
    before = copy.deepcopy(source)
    report = api().summarize(source, [2026, 2027])
    assert source == before
    assert report["complete"] is True and report["missing"] == []
    assert report["paper_qualified"] is False
    assert report["scope"] == "historical_internal_check"
    assert len(report["rows"]) == 60  # 4 jobs * (2 FIT + 3 CHECK arms) * 3 tasks
    assert {row["training_seed"] for row in report["rows"]} == {2026, 2027}
    assert {row["task"] for row in report["rows"]} == {"all", "gsm8k", "mbpp"}
    row = find(report["rows"], method="exact", training_seed=2026,
        scope="fit", arm="final", task="gsm8k")
    assert row["quality"] == 75 and row["quality_target"] == .75
    assert row["quality_shortfall"] == 0.
    assert row["joint"] is None  # FIT has no per-task joint/latency measurements.
    row = find(report["rows"], method="exact", training_seed=2026,
        scope="historical_internal_check", arm="policy", task="all")
    assert row["quality"] == .7 and row["occurrences"] == 200
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_optional_fit_trace_metrics_report_per_task_joint_and_latency():
    source = records()
    for item in source:
        item["fit"]["metrics"] = {arm: describe() for arm in ("start", "final")}
    report = api().summarize(source, [2026, 2027])
    row = find(report["rows"], method="exact", training_seed=2026,
        scope="fit", arm="final", task="mbpp")
    assert row["joint"] == 50 and row["mean_latency_s"] == 10.
    assert row["p95_latency_s"] == 12. and row["quality"] == 75


@pytest.mark.parametrize("task", ["all", "gsm8k", "mbpp"])
def test_aggregates_use_sample_std_over_seeds_not_repeated_requests(task):
    report = api().summarize(records(), [2026, 2027])
    row = find(report["aggregates"], method="exact", arm="policy", task=task,
        metric="quality")
    assert row["scope"] == "historical_internal_check"
    assert row["n"] == 2
    assert row["mean"] == pytest.approx(.8)
    assert row["std"] == pytest.approx(math.sqrt(.02))
    assert {row["metric"] for row in report["aggregates"]} >= {
        "quality", "joint", "mean_latency_s", "p95_latency_s", "probes"}


def test_paired_deltas_match_method_by_seed_not_input_order():
    report = api().summarize(list(reversed(records())), [2026, 2027])
    assert len(report["paired"]) == 6
    row = find(report["paired"], training_seed=2026, task="gsm8k")
    assert row["comparison"] == "exact-minus-legacy"
    assert row["quality_delta"] == pytest.approx(.1)
    assert row["joint_delta"] == pytest.approx(.2)
    assert row["mean_latency_s_delta"] == -3.
    assert row["p95_latency_s_delta"] == -3.
    agg = find(report["paired_aggregates"], task="gsm8k", metric="quality_delta")
    assert agg["n"] == 2 and agg["mean"] == pytest.approx(.2)
    assert agg["std"] == pytest.approx(math.sqrt(.02))


def test_single_seed_std_is_unknown_and_single_method_does_not_invent_pairs():
    report = api().summarize([record()], [2026], methods=("exact",))
    assert report["complete"] is True
    assert all(row["n"] == 1 and row["std"] is None for row in report["aggregates"])
    assert report["paired"] == [] and report["paired_aggregates"] == []


def test_task_regression_against_each_baseline_cannot_cancel_across_tasks_or_seeds():
    source = [record(seed=2026), record(seed=2027)]
    policy = source[0]["check"]["metrics"]["policy"]
    policy["quality"] = .75
    policy["per_task"]["gsm8k"]["quality"] = .5
    policy["per_task"]["mbpp"]["quality"] = 1.
    source[1]["check"]["metrics"]["policy"] = describe(1.)
    report = api().summarize(source, [2026, 2027], methods=("exact",))
    assert report["quality_preserved"] is False
    deficits = report["quality_deficits"]
    assert len(deficits) == 2
    assert {row["reference"] for row in deficits} == {"warmstart", "quality_first"}
    assert all(row["task"] == "gsm8k" and row["training_seed"] == 2026
        and row["quality_delta"] == -.25 for row in deficits)
    row = find(report["rows"], method="exact", training_seed=2026,
        scope="historical_internal_check", arm="policy", task="gsm8k")
    assert row["quality_delta_vs_warmstart"] == -.25
    assert row["quality_delta_vs_quality_first"] == -.25


@pytest.mark.parametrize("missing_kind", ["job", "check", "fit", "task", "fit_task", "arm"])
def test_partial_reports_list_missing_data_and_never_aggregate_or_claim_success(missing_kind):
    source = records()
    if missing_kind == "job":
        source.pop()
    elif missing_kind in ("fit", "check"):
        source[0].pop(missing_kind)
    elif missing_kind == "task":
        source[0]["check"]["metrics"]["policy"]["per_task"].pop("mbpp")
    elif missing_kind == "fit_task":
        source[0]["fit"]["final"]["quality"].pop("mbpp")
    else:
        source[0]["check"]["metrics"].pop("warmstart")
    report = api().summarize(source, [2026, 2027])
    assert report["complete"] is False and report["missing"]
    assert report["aggregates"] == [] and report["paired"] == []
    assert report["paired_aggregates"] == []
    assert "quality_preserved" not in report and "success" not in report
    assert report["paper_qualified"] is False
    assert all("method" in item and "training_seed" in item for item in report["missing"])


def test_empty_input_lists_every_expected_job():
    report = api().summarize([], [2026, 2027])
    assert report["complete"] is False
    assert [(item["method"], item["training_seed"]) for item in report["missing"]] == [
        ("exact", 2026), ("exact", 2027), ("legacy", 2026), ("legacy", 2027)]


@pytest.mark.parametrize("seeds,methods", [([], ("exact",)), ([2026, 2026], ("exact",)),
    ([True], ("exact",)), ([2026.0], ("exact",)), ([2026], ()),
    ([2026], ("exact", "exact")), ([2026], ("unexpected",)),
    ("2026", ("exact",)), ([2026], "exact")])
def test_invalid_expected_grid_raises(seeds, methods):
    with pytest.raises(ValueError):
        api().summarize([], seeds, methods)


@pytest.mark.parametrize("kind", ["duplicate", "method", "seed", "bool_seed", "no_seed",
    "bad_fit", "bad_check", "bad_tasks", "extra_task", "missing_metric", "bad_quality"])
def test_malformed_records_raise_even_when_grid_is_incomplete(kind):
    source = [record()]
    if kind == "duplicate":
        source.append(copy.deepcopy(source[0]))
    elif kind in ("method", "seed", "bool_seed"):
        key, value = {"method": ("method", "bad"), "seed": ("training_seed", 999),
            "bool_seed": ("training_seed", True)}[kind]
        source[0][key] = value
    elif kind == "no_seed":
        source[0].pop("training_seed")
    elif kind in ("bad_fit", "bad_check"):
        source[0][kind[4:]] = []
    elif kind == "bad_tasks":
        source[0]["check"]["metrics"]["policy"]["per_task"] = []
    elif kind == "extra_task":
        source[0]["check"]["metrics"]["policy"]["per_task"]["other"] = {}
    elif kind == "missing_metric":
        source[0]["check"]["metrics"]["policy"].pop("joint")
    else:
        source[0]["fit"]["quality"] = "passed"
    with pytest.raises(ValueError):
        api().summarize(source, [2026, 2027])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), "0.5", None, True])
@pytest.mark.parametrize("location", ["check", "check_task", "fit", "fit_constraint"])
def test_nonfinite_or_nonnumeric_metrics_raise(bad, location):
    item = record()
    if location == "check":
        item["check"]["metrics"]["policy"]["quality"] = bad
    elif location == "check_task":
        item["check"]["metrics"]["policy"]["per_task"]["mbpp"]["probes"] = bad
    elif location == "fit":
        item["fit"]["final"]["latency_s"] = bad
    else:
        item["fit"]["quality"]["per_task"]["mbpp"]["shortfall"] = bad
    with pytest.raises(ValueError):
        api().summarize([item], [2026], methods=("exact",))


@pytest.mark.parametrize("metric,bad", [("quality", -.01), ("quality", 1.01),
    ("joint", -1.), ("joint", 2.), ("mean_latency_s", -1.),
    ("p95_latency_s", -1.), ("probes", -1), ("probes", 1.5),
    ("occurrences", -1), ("occurrences", 1.5), ("unique_requests", -1)])
def test_impossible_check_rates_counts_and_latencies_raise(metric, bad):
    item = record()
    item["check"]["metrics"]["policy"][metric] = bad
    with pytest.raises(ValueError):
        api().summarize([item], [2026], methods=("exact",))


@pytest.mark.parametrize("kind", ["task_total", "arm_count", "seed_count", "zero_task",
    "too_many_requests", "too_many_probes"])
def test_truncated_or_mismatched_request_counts_cannot_be_reported_as_complete(kind):
    source = [record(seed=2026), record(seed=2027)]
    policy = source[0]["check"]["metrics"]["policy"]
    if kind == "task_total":
        policy["per_task"]["gsm8k"]["occurrences"] = 99
    elif kind == "arm_count":
        policy["occurrences"] = 400
        for values in policy["per_task"].values():
            values["occurrences"] = 200
    elif kind == "seed_count":
        for values in source[0]["check"]["metrics"].values():
            values["occurrences"] = 400
            for task in values["per_task"].values():
                task["occurrences"] = 200
    elif kind == "zero_task":
        policy["per_task"]["gsm8k"]["occurrences"] = 0
    elif kind == "too_many_requests":
        policy["unique_requests"] = 201
    else:
        policy["probes"] = 201
    with pytest.raises(ValueError):
        api().summarize(source, [2026, 2027], methods=("exact",))


def test_writer_does_not_create_output_for_nonfinite_report(tmp_path):
    out = tmp_path / "invalid"
    with pytest.raises(ValueError):
        api().write_report({"quality": float("nan")}, out)
    assert not out.exists()


@pytest.mark.parametrize("complete", [True, False])
def test_writer_roundtrips_json_and_flat_csv_with_headers_even_when_incomplete(tmp_path, complete):
    report = api().summarize(records() if complete else [], [2026, 2027])
    out = tmp_path / "nested" / "report"
    api().write_report(report, out)
    assert {path.name for path in out.iterdir()} == {"summary.json", "summary.csv", "aggregates.csv"}
    assert json.loads((out / "summary.json").read_text(encoding="utf-8")) == report
    with (out / "summary.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        assert {"method", "training_seed", "scope", "task"} <= set(reader.fieldnames)
        assert len(rows) == len(report["rows"])
        if complete:
            row = find(rows, method="exact", training_seed="2026", arm="policy", task="gsm8k")
            assert float(row["quality_delta_vs_warmstart"]) == pytest.approx(-.05)
    with (out / "aggregates.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        assert {"mean", "std", "n", "metric", "task"} <= set(reader.fieldnames)
        rows = list(reader)
        assert len(rows) == len(report["aggregates"]) + len(report["paired_aggregates"])
        if complete:
            assert {row["kind"] for row in rows} == {"method", "paired"}
