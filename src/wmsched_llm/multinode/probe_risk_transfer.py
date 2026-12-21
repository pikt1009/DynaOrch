"""Bounded fit-only trajectory relabeling; external evaluation is not exposed."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch

from .alignment import _plain, training_view
from .probe_risk_grpo import RiskController, attach_feedback
from .probe_risk_runtime import risk_rollout
from .routing import reward, training_returns
from .session import MultiNodeSession, digest


def fit_components(data, predictor, bank, *, variant, candidate=2):
    from .probe_risk import NumericRisk, oof_risk, select_cutoff
    from .probe_risk_runtime import PostProbeRisk
    from .quality import pack_requests
    from ..world_model.features import RunningNormalizer

    packed = pack_requests(data)
    keys, targets = packed["keys"], packed["targets"]
    priors = {task: targets[[index for index, key in enumerate(keys) if key[0] == task]].mean(0).tolist() + [0.]
        for task in sorted({key[0] for key in keys})}
    data["quality_baseline"] = priors
    index = {key: number for number, key in enumerate(bank["keys"])}
    features = bank[variant][[index[key] for key in keys]]
    references = torch.tensor([int(torch.tensor(priors[key[0]][:-1]).argmax()) for key in keys])
    deltas = (targets[:, candidate] - targets.gather(1, references[:, None]).flatten()).numpy()
    labels = deltas.astype(int) + 1
    local_folds = [[] for _ in range(3)]
    for task in priors:
        ids = [index for index, key in enumerate(keys) if key[0] == task]
        for number in range(3):
            local_folds[number].extend(ids[number::3])
    selections = {task: dict(cutoff=None, reason="insufficient fit OOF support") for task in priors}
    if all(local_folds) and len(keys) >= 6:
        plan = [dict(holdout=held, refit=sorted(set(range(len(keys))) - set(held))) for held in local_folds]
        probabilities, folds = oof_risk(features, labels, plan)
        public = np.array([key in bank.get("public", set(keys)) for key in keys])
        public_keys = [key for key, flag in zip(keys, public) if flag]
        for task in priors:
            selections[task] = select_cutoff((probabilities[:, 2] - probabilities[:, 0])[public],
                deltas[public], folds[public], public_keys, keys, task)
    head = NumericRisk.fit(features, labels)
    states = []
    for episode in data["episodes"]["train"]:
        session = MultiNodeSession(episode, data["catalog"], data["nodes"], data["config"])
        while not session.env.done:
            session.begin_decision(enable_probe=False)
            states.append(session.state().clone())
            task = episode["datasets"][session.env.cursor]
            action = int(torch.tensor(priors[task]).masked_fill(~session.mask(), -torch.inf).argmax())
            session.step(action)
    normalizer = RunningNormalizer(len(data["state_names"])).fit(torch.stack(states))
    return dict(predictor=predictor, normalizer=normalizer,
        scorer=PostProbeRisk(bank, head, variant), cutoffs={task: item["cutoff"] for task, item in selections.items()},
        selections=selections, quality_baseline=priors, training_keys=keys)


def corpus_drift(before, after):
    def indexed(corpus):
        return {tuple(event[key] for key in ("episode", "step", "phase")): index
            for index, event in enumerate(corpus["events"])}
    old, new = indexed(before), indexed(after)
    common = sorted(set(old) & set(new))
    return dict(common_events=len(common), lost_events=len(set(old) - set(new)),
        added_events=len(set(new) - set(old)),
        changed_states=sum(not torch.equal(before["states"][old[event]], after["states"][new[event]]) for event in common),
        changed_preferences=sum(int(before["returns"][old[event]].argmax()) !=
            int(after["returns"][new[event]].argmax()) for event in common))


def partition_views(data, plan):
    fit = list(map(tuple, plan["fit_keys"]))
    holdout = list(map(tuple, plan["holdout_keys"]))
    if (not fit or not holdout or set(fit) & set(holdout)
            or len(set(fit)) != len(fit) or len(set(holdout)) != len(holdout)):
        raise ValueError("Empty partition, duplicate identities or fit/holdout overlap")
    return training_view(data, fit, holdout), training_view(data, holdout, fit)


class ForcedBranch(RiskController):
    def __init__(self, *args, target, choice, **kwargs):
        super().__init__(*args, **kwargs)
        self.target, self.choice, self.captured = target, choice, None

    def choose(self, session, forecast, **kwargs):
        selected = super().choose(session, forecast, **kwargs)
        if (kwargs["step"], kwargs["phase"]) == self.target:
            if self.captured is not None:
                raise ValueError("Repeated branch target")
            self.captured = self.entries[-1]["states"].detach().cpu().clone()
            return bool(self.choice)
        return selected


def collect_branches(actor, data, predictor, scorer, cutoffs, normalizer,
        references, constraint, *, budget, seed, candidate=2, events=None):
    if type(budget) is not int or budget < 1:
        raise ValueError("Positive bounded branch budget required")
    scout = RiskController(actor, normalizer, sampling=False, seed=seed, epsilon=0.)
    risk_rollout(data, data["episodes"]["train"], predictor, scorer, cutoffs,
        candidate=candidate, controller=scout)
    reachable = {(entry["episode"], entry["step"], entry["phase"]) for entry in scout.entries}
    if events is None:
        rng = np.random.default_rng(seed)
        pools = []
        for phase in (0, 1):
            pool = sorted(event for event in reachable if event[2] == phase)
            pools.append([pool[int(index)] for index in rng.permutation(len(pool))])
        selected = []
        while any(pools) and len(selected) < budget:
            for pool in pools:
                if pool and len(selected) < budget:
                    selected.append(pool.pop())
    else:
        selected = [tuple(event[key] for key in ("episode", "step", "phase")) for event in events]
        if len(selected) > budget or len(set(selected)) != len(selected) or not set(selected) <= reachable:
            raise ValueError("Unreachable, duplicated or over-budget branch events")
    states, values, records = [], [], []
    fields = ("joint_action", "probe_s", "latency_s", "quality", "switch_s")
    for episode_id, step, phase in selected:
        branches, captured, prefixes = [], [], []
        episode = data["episodes"]["train"][episode_id]
        for choice in (0, 1):
            controller = ForcedBranch(actor, normalizer, sampling=False, seed=seed, epsilon=0.,
                target=(step, phase), choice=choice)
            rows = risk_rollout(data, [episode], predictor, scorer, cutoffs,
                candidate=candidate, controller=controller)
            if controller.captured is None:
                raise ValueError("Unreachable branch target")
            attach_feedback(rows, references[episode_id])
            captured.append(controller.captured)
            prefixes.append([[row[key] for key in fields] for row in rows[:step]])
            branches.append(dict(return_to_go=training_returns(rows, credit="return_to_go",
                quality_constraint=constraint)[step],
                raw_return_to_go=training_returns(rows, credit="return_to_go")[step],
                quality={task: sum(row["quality"] for row in rows if row["dataset"] == task)
                    for task in constraint.reference["targets"]},
                joint=sum(row["joint_satisfied"] for row in rows),
                total_latency_s=sum(row["latency_s"] for row in rows),
                probe_service_s=sum(row["probe_s"] for row in rows),
                switch_s=sum(row["switch_s"] for row in rows)))
        if not torch.equal(captured[0], captured[1]) or prefixes[0] != prefixes[1]:
            raise ValueError("Counterfactual branch prefix/state mismatch")
        states.append(captured[0].flatten())
        values.append([branch["return_to_go"] for branch in branches])
        records.append(dict(episode=episode_id, step=step, phase=phase, branches=branches))
    state_dim = actor.policy_net[0].in_features
    return dict(training_only=True,
        training_keys=sorted({key for ep in data["episodes"]["train"]
            for key in zip(ep["datasets"], ep["request_ids"])}),
        source_actor_sha256=digest(_plain(actor.state_dict())),
        states=torch.stack(states) if states else torch.empty(0, state_dim),
        returns=torch.tensor(values, dtype=torch.float64).reshape(-1, 2),
        events=[{key: record[key] for key in ("episode", "step", "phase")} for record in records],
        records=records, reachable_events=len(reachable), shared_prefix_verified=True)


def passes_gate(comparisons):
    return bool(comparisons) and all(
        all(value["sum"] >= 0 and value["ci95"][0] >= 0 for value in item["quality"].values())
        and item["joint"]["ci95"][0] > 0
        and item["mean_latency_delta"] <= 0 and item["p95_latency_delta"] <= 0
        for item in comparisons)


def train_warmstart(data, restored, scorer, cutoffs, config, budget, *, refresh, candidate=2):
    from .alignment import reference_rollout
    from .probe_risk_grpo import actor_for, _reference_state
    from .probe_risk_replay import summary
    from .probe_risk_warmstart import prepare_warmstart_batch, fit_counterfactual_warmstart
    from .service_quality import QualityConstraint

    began = time.perf_counter()
    actor = actor_for(data, config, "cpu")
    initial = copy.deepcopy(actor.state_dict())
    reference = reference_rollout(data, data["episodes"]["train"])
    references = {index: [row for row in reference if row["episode"] == index]
        for index in range(len(data["episodes"]["train"]))}
    constraint = QualityConstraint(_reference_state(reference), training_reference="same_stream")
    keys = sorted({key for ep in data["episodes"]["train"] for key in zip(ep["datasets"], ep["request_ids"])})
    binding = digest(keys)
    def measure(stage, epoch):
        controller = RiskController(actor, restored["normalizer"], sampling=False, seed=config["seed"], epsilon=0.)
        rows = risk_rollout(data, data["episodes"]["train"], restored["predictor"], scorer, cutoffs,
            candidate=candidate, controller=controller)
        attach_feedback(rows, reference)
        mean_reward = float(np.mean([reward(row) for row in rows]))
        return constraint.rank(rows, mean_reward), dict(stage=stage, epoch=epoch,
            quality=constraint.evaluate(rows), metrics=summary(rows), mean_reward=mean_reward)
    best_rank, first = measure(0, 0)
    initial_rank = best_rank
    best, selected, history, corpora = copy.deepcopy(initial), first, [first], []
    optimizer_steps = 0
    for stage in range(1, budget["rounds"] + 1):
        source = copy.deepcopy(actor.state_dict())
        if not refresh:
            actor.load_state_dict(initial)
        corpus = collect_branches(actor, data, restored["predictor"], scorer, cutoffs,
            restored["normalizer"], references, constraint,
            budget=budget["events_per_round"], seed=config["seed"], candidate=candidate)
        corpus.update(initializer_binding=binding, predictor_sha256=restored["predictor"].checkpoint_hash)
        corpora.append(corpus)
        actor.load_state_dict(source)
        combined = dict(corpus, states=torch.cat([item["states"] for item in corpora]),
            returns=torch.cat([item["returns"] for item in corpora]))
        if not len(combined["returns"]) or not ((combined["returns"][:, 1] - combined["returns"][:, 0]).abs() > 1e-8).any():
            history.append(dict(stage=stage, skipped=True, reason="no informative fit branches"))
            continue
        batch = prepare_warmstart_batch(combined, training_keys=keys, initializer_binding=binding,
            predictor_sha256=restored["predictor"].checkpoint_hash, state_dim=actor.policy_net[0].in_features)
        steps = budget["gradient_steps_per_round"]
        snapshots = fit_counterfactual_warmstart(actor, batch, dict(seed=config["seed"], epochs=steps,
            learning_rate=budget["learning_rate"], batch_size=len(batch["actions"]),
            checkpoint_every=max(1, steps // 2)))
        optimizer_steps += steps
        for snapshot in snapshots[1:]:
            actor.load_state_dict(snapshot["router"])
            rank, report = measure(stage, snapshot["epoch"])
            report.update(loss=snapshot["loss"], weighted_accuracy=snapshot["weighted_accuracy"])
            history.append(report)
            if rank > best_rank:
                best_rank, best, selected = rank, copy.deepcopy(actor.state_dict()), report
        actor.load_state_dict(best)
        print(dict(refresh=refresh, stage=stage, events=len(corpus["events"]),
            selected_joint=selected["metrics"]["joint"]), flush=True)
    actor.eval()
    return dict(actor=actor, router=best, corpora=corpora, history=history,
        selected_quality=selected["quality"], selected=selected, progress_gate=best_rank > initial_rank,
        training_keys=keys, optimizer_steps=optimizer_steps, holdout_used=False,
        drift=corpus_drift(corpora[0], corpora[-1]), elapsed_s=time.perf_counter() - began)
