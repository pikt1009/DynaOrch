"""CPU-only request-grouped TRAIN diagnosis and a final internal holdout gate."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from .alignment import file_hash, reference_rollout
from .alignment_report import paired_interval
from .probe_risk_grpo import DEFAULTS, RiskController, actor_for, checkpoint_binding, fit_policy, restore_actor
from .probe_risk_replay import summary
from .probe_risk_runtime import risk_rollout
from .probe_risk_train import load_inputs
from .probe_risk_transfer import fit_components, partition_views, passes_gate, train_warmstart
from .session import digest


def describe(rows):
    frame = pd.DataFrame(rows)
    result = summary(rows)
    result.update(switch_count=int(frame.switched.sum()), switch_service_s=float(frame.switch_s.sum()),
        probe_attempts=int(frame.probe_attempted.sum()) if "probe_attempted" in frame else 0,
        probe_wait_s=float(frame.probe_wait_s.fillna(0).sum()) if "probe_wait_s" in frame else 0.,
        decision_compute_s=float(frame.decision_compute_ms.sum() / 1000.) if "decision_compute_ms" in frame else None)
    result["per_task"] = {task: summary(group.to_dict("records"))
        for task, group in frame.groupby("task", sort=True)}
    return result


def compare(left, right):
    first, second = pd.DataFrame(left), pd.DataFrame(right)
    return dict(quality={task: paired_interval(first.loc[first.task == task],
        second.loc[second.task == task], "quality") for task in sorted(first.task.unique())},
        joint=paired_interval(first, second, "joint_satisfied"),
        latency=paired_interval(first, second, "latency_s"),
        mean_latency_delta=float(first.latency_s.mean() - second.latency_s.mean()),
        p95_latency_delta=float(first.latency_s.quantile(.95) - second.latency_s.quantile(.95)))


def annotate(rows):
    for row in rows:
        row.update(task=row["dataset"], request=row["request_id"],
            source_episode=row["episode"], source_cursor=row["step"])
    return rows


def feature_audit(actor, corpus, data):
    states = corpus["states"].float()
    if not len(states):
        return dict(events=0)
    mask = torch.ones(len(states), 2)
    bias = torch.tensor([0., 1.]).expand(len(states), 2)
    dimension = len(data["state_names"])
    groups = dict(queue=[node * 17 + index for node in range(len(data["nodes"])) for index in (0, 1, 2)],
        request=[node * 17 + index for node in range(len(data["nodes"])) for index in (6, 7, 8, 9, 12, 13, 14, 15, 16)],
        forecast=list(range(dimension, dimension + 3 * len(data["actions"]))),
        phase_and_score=[states.shape[1] - 3, states.shape[1] - 2])
    actor.eval()
    with torch.no_grad():
        logits = actor(states, mask, logit_bias=bias)
        margin = logits[:, 1] - logits[:, 0]
        result = dict(events=len(states), continue_choices=int((margin >= 0).sum()),
            margin_min=float(margin.min()), margin_max=float(margin.max()), interventions={})
        for name, columns in groups.items():
            changed = states.clone()
            changed[:, columns] = states[:, columns].roll(1, 0)
            new = actor(changed, mask, logit_bias=bias)
            result["interventions"][name] = dict(action_changes=int((new.argmax(-1) != logits.argmax(-1)).sum()),
                mean_absolute_margin_change=float(((new[:, 1] - new[:, 0]) - margin).abs().mean()))
    return result


def experiment(data, restored, bank, plan, out, *, initializer_binding, candidate=2):
    began = time.perf_counter()
    out = Path(out)
    fit, holdout = partition_views(data, plan)
    components = fit_components(fit, restored["predictor"], bank, variant=plan["head_variant"], candidate=candidate)
    holdout["quality_baseline"] = copy.deepcopy(components["quality_baseline"])
    scorer, cutoffs = components["scorer"], components["cutoffs"]
    local_restored = {key: components[key] for key in ("predictor", "normalizer")}
    config = dict(DEFAULTS, seed=plan["seed"], grouping="shared_prefix")
    config.update(plan["grpo"])
    torch.save(dict(training_keys=components["training_keys"], head_state=scorer.head.state(),
        cutoffs=cutoffs, cutoff_selections=components["selections"],
        quality_baseline=components["quality_baseline"],
        normalizer=components["normalizer"].state_dict()), out / "fit_components.pt")
    setup_elapsed = time.perf_counter() - began
    arms = {"initializer_fit_rebuilt": actor_for(fit, config, "cpu")}
    training, frozen = {}, True
    for name, refresh in (("static", False), ("aggregation", True)):
        folder = out / name
        folder.mkdir(exist_ok=False)
        trained = train_warmstart(fit, local_restored, scorer, cutoffs, config,
            plan["warmstart"], refresh=refresh, candidate=candidate)
        for index, corpus in enumerate(trained["corpora"]):
            torch.save(corpus, folder / ("corpus_" + str(index) + ".pt"))
        source_hash = digest([file_hash(folder / ("corpus_" + str(index) + ".pt"))
            for index in range(len(trained["corpora"]))])
        warm = dict(protocol="paired_risk_counterfactual_warmstart_v1", config=config,
            initializer_binding=initializer_binding, predictor_sha256=restored["predictor"].checkpoint_hash,
            actions_sha256=digest(fit["actions"]), head_state=scorer.head.state(), cutoffs=cutoffs,
            training_keys=trained["training_keys"], router=trained["router"],
            normalizer={key: getattr(components["normalizer"], key).clone() for key in ("mean", "std")},
            source_corpus_sha256=source_hash, selected_warmstart_epoch=trained["selected"]["epoch"],
            train_progress_gate=trained["progress_gate"])
        warm["binding"] = checkpoint_binding(warm)
        torch.save(warm, folder / "warmstart.pt")
        if name == "static":
            arms["static_warmstart"] = trained["actor"]
        actor, saved, history = fit_policy(fit, local_restored, scorer, cutoffs, config,
            folder / "grpo", "cpu", candidate=candidate,
            metadata=dict(initializer_binding=initializer_binding, internal_plan_sha256=digest(plan)),
            warmstart=warm if trained["progress_gate"] else None)
        loaded = torch.load(folder / "grpo" / "best.pt", weights_only=True, map_location="cpu")
        reloaded = restore_actor(loaded, fit, local_restored, scorer, cutoffs, "cpu")
        frozen = frozen and all(torch.equal(actor.state_dict()[key], value)
            for key, value in reloaded.state_dict().items())
        arm = "static_warmstart_grpo" if name == "static" else "current_policy_aggregation_grpo"
        arms[arm] = reloaded
        disagreements = sum(int(np.argmax([branch["return_to_go"] for branch in record["branches"]])) !=
            int(np.argmax([branch["raw_return_to_go"] for branch in record["branches"]]))
            for corpus in trained["corpora"] for record in corpus["records"])
        training[name] = dict(warmstart={key: value for key, value in trained.items()
            if key not in ("actor", "router", "corpora")}, grpo_history=history,
            grpo_best_epoch=saved["best_epoch"], grpo_optimizer_steps=saved["optimizer_steps"],
            grpo_elapsed_s=saved["training_elapsed_s"], shaped_vs_raw_branch_preference_disagreements=disagreements,
            feature_audit=feature_audit(reloaded, trained["corpora"][-1], fit))
        (folder / "training_report.json").write_text(json.dumps(training[name], indent=2), encoding="utf-8")
    return finish(arms, training, frozen, fit, holdout, components, plan, out, candidate, began, setup_elapsed)


def finish(arms, training, frozen, fit, holdout, components, plan, out, candidate, began, setup_elapsed):
    arms["aggregation_disabled"] = arms["static_warmstart_grpo"]
    trace = {"quality_first": annotate(reference_rollout(holdout, holdout["episodes"]["train"]))}
    deterministic = ("joint_action", "probe_status", "used_probe", "probe_s", "quality", "latency_s", "switch_s")
    evaluation_began = time.perf_counter()
    for name, actor in arms.items():
        if name == "aggregation_disabled":
            trace[name] = copy.deepcopy(trace["static_warmstart_grpo"])
            continue
        controller = RiskController(actor, components["normalizer"], sampling=False, seed=plan["seed"], epsilon=0.)
        rows = risk_rollout(holdout, holdout["episodes"]["train"], components["predictor"],
            components["scorer"], components["cutoffs"], candidate=candidate, controller=controller)
        repeated = risk_rollout(holdout, holdout["episodes"]["train"], components["predictor"],
            components["scorer"], components["cutoffs"], candidate=candidate,
            controller=RiskController(actor, components["normalizer"], sampling=False, seed=plan["seed"], epsilon=0.))
        if len(rows) != len(repeated) or any(any(left[key] != right[key] for key in deterministic)
                for left, right in zip(rows, repeated)):
            raise ValueError("Frozen holdout decisions or costs do not reproduce")
        trace[name] = annotate(rows)
    evaluation_elapsed = time.perf_counter() - evaluation_began
    metrics = {name: describe(rows) for name, rows in trace.items()}
    comparisons = {name: {reference: compare(rows, trace[reference])
        for reference in ("quality_first", "initializer_fit_rebuilt", "static_warmstart_grpo")}
        for name, rows in trace.items() if name != "quality_first"}
    chosen = comparisons["current_policy_aggregation_grpo"]
    quality_first_pass = all(value["sum"] >= 0 and value["ci95"][0] >= 0
        for value in chosen["quality_first"]["quality"].values())
    passed = quality_first_pass and passes_gate([chosen["initializer_fit_rebuilt"], chosen["static_warmstart_grpo"]])
    for name, rows in trace.items():
        pd.DataFrame(rows).to_parquet(out / (name + "_holdout.parquet"), index=False)
    result = dict(protocol="request_grouped_train_transfer_v1", device="cpu", seed=plan["seed"],
        fit_requests=len(plan["fit_keys"]), holdout_requests=len(plan["holdout_keys"]),
        fit_components=dict(cutoffs=components["cutoffs"], selections=components["selections"],
            priors=components["quality_baseline"]), training=training, holdout=metrics, comparisons=comparisons,
        aggregation_disabled_alias="static_warmstart_grpo: identical algorithm, budgets, seeds and tensors",
        frozen_restore_verified=frozen, internal_holdout_pass=bool(passed),
        functionality_verified=True, paper_effect_established=False, reserved_scored=False,
        external_evaluation_performed=False, gpu_run_recommended=bool(passed),
        elapsed_s=time.perf_counter() - began, setup_elapsed_s=setup_elapsed,
        holdout_evaluation_elapsed_s=evaluation_elapsed,
        limitations=["historically exposed frozen world model; conditional internal holdout, not blind",
            "fit-rebuilt original method, not reuse of contaminated historical checkpoints",
            "one seed, bounded pilot; conditional request bootstrap does not refit models or queues",
            "service clock charges existing decision proxy; actual compute reported separately",
            "fixed residency: reload cost zero, action changes are not model migrations",
            "aggregation-disabled control is an exact alias, not an independent replication"])
    (out / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--initializer", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    began = time.perf_counter()
    root, out = Path(args.root).resolve(), Path(args.out_dir).resolve()
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    if file_hash(args.initializer) != plan["initializer_sha256"]:
        raise ValueError("Locked initializer hash changed")
    artifact, data, restored, bank = load_inputs(root, args.initializer, "cpu")
    universe = {tuple(key) for key, fold in zip(artifact["keys"], artifact["assignment"])
        if fold != plan["source_fold"]}
    if set(map(tuple, plan["fit_keys"])) | set(map(tuple, plan["holdout_keys"])) != universe:
        raise ValueError("Locked internal partition escaped original TRAIN fold")
    out.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), Path(__file__).with_name("probe_risk_transfer.py"),
        Path(__file__).with_name("probe_risk_grpo.py"), Path(__file__).with_name("probe_risk_warmstart.py")]
    protocol = dict(plan_sha256=file_hash(args.plan), initializer_sha256=file_hash(args.initializer),
        code_sha256={path.name: file_hash(path) for path in sources}, device="cpu",
        external_scored=False, reserved_scored=False, status="started")
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    try:
        report = experiment(data, restored, bank, plan, out, initializer_binding=artifact["binding"])
    except Exception as error:
        (out / "failure.json").write_text(json.dumps(dict(error=repr(error),
            elapsed_s=time.perf_counter() - began, reserved_scored=False), indent=2), encoding="utf-8")
        raise
    print(json.dumps({key: report[key] for key in ("internal_holdout_pass", "elapsed_s", "gpu_run_recommended")}), flush=True)


if __name__ == "__main__":
    main()
