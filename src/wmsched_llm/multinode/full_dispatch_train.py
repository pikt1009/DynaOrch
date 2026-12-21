"""Fit-only counterfactual pretraining and same-state, actual-policy GRPO."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .alignment import _plain, reference_rollout
from .full_dispatch import PROTOCOL, FEATURES, dispatch_actor, rollout
from .probe_risk_grpo import attach_feedback, _reference_state
from .probe_risk_opportunity import outcome, select_positions, signature
from .routing import reward, training_returns
from .service_quality import QualityConstraint
from .session import digest


def teacher_action(branches, incumbent, legal):
    reference = branches[incumbent]
    safe = [action for action in legal if all(branches[action]["quality"][task] >= value
        for task, value in reference["quality"].items())]
    return max(safe, key=lambda action: (branches[action]["reward"], action == incumbent))


def quality_loss(logits, scores, tasks, targets, multipliers):
    expected = (logits.softmax(-1) * scores).sum(-1)
    loss, gaps = expected.new_zeros(()), {}
    for task in sorted(targets):
        mask = torch.tensor([value == task for value in tasks], device=expected.device)
        if not mask.any(): raise ValueError("Missing FIT task in quality support")
        gap = targets[task] - expected[mask].mean()
        gaps[task] = float(gap.detach())
        loss = loss + multipliers[task] * gap
    return loss, gaps


def quality_support(data, entries, device):
    scores, tasks = [], []
    for entry in entries:
        ep = data["episodes"]["train"][entry["episode"]]
        row = [float(ep["quality"][entry["step"], action["registry_index"]] >= 1.)
            if action["kind"] == "dispatch" else 0. for action in data["actions"]]
        scores.append(row); tasks.append(entry["task"])
    return dict(states=torch.cat([item["states"] for item in entries]).to(device),
        masks=torch.cat([item["action_masks"] for item in entries]).to(device),
        biases=torch.cat([item["logit_bias"] for item in entries]).to(device),
        scores=torch.tensor(scores, device=device), tasks=tasks)


def exact_branches(data, predictor, scorer, cutoffs, normalizer, actor, binary, event, *, candidate=2):
    episode = data["episodes"]["train"][event["episode"]]
    baseline, controller = rollout(data, predictor, scorer, cutoffs, normalizer, actor, binary,
        episodes=[episode], candidate=candidate)
    target = controller.entries[event["step"]]
    if "states" in event and not torch.equal(target["states"], event["states"]):
        raise ValueError("Source dispatch state changed before branching")
    branches = {int(target["actions"].item()): (baseline, target)}
    for action in target["legal"]:
        if action in branches:
            continue
        rows, alternative = rollout(data, predictor, scorer, cutoffs, normalizer, actor, binary,
            episodes=[episode], candidate=candidate, forced=dict(target=(0, event["step"]), action=action))
        entry = alternative.entries[event["step"]]
        if (not torch.equal(entry["states"], target["states"]) or
                not torch.equal(entry["action_masks"], target["action_masks"]) or
                [signature(row) for row in rows[:event["step"]]] != [signature(row) for row in baseline[:event["step"]]]):
            raise ValueError("Counterfactual dispatch prefix/state mismatch")
        branches[action] = (rows, entry)
    return branches, target


def collect_dispatch_groups(data, predictor, scorer, cutoffs, normalizer, actor, binary,
        events, references, constraint, *, seed, samples, epsilon, candidate=2):
    device = next(actor.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    batches, feedback = [], []
    for number, (episode, step) in enumerate(events):
        branches, target = exact_branches(data, predictor, scorer, cutoffs, normalizer, actor, binary,
            dict(episode=episode, step=step), candidate=candidate)
        with torch.no_grad():
            logits = actor(target["states"], target["action_masks"], logit_bias=target["logit_bias"],
                exploration_epsilon=epsilon)
            selected = torch.multinomial(logits.softmax(-1), samples, replacement=True, generator=generator).flatten()
            old = logits.log_softmax(-1)[0, selected]
        values = {}
        for action in selected.unique().tolist():
            rows = branches[action][0]
            attach_feedback(rows, references[episode])
            values[action] = training_returns(rows, credit="return_to_go", quality_constraint=constraint)[step]
        for action in selected.tolist():
            feedback.extend(branches[action][0])
        batches.append(dict(states=target["states"].expand(samples, -1).clone(),
            action_masks=target["action_masks"].expand(samples, -1).clone(),
            logit_bias=target["logit_bias"].expand(samples, -1).clone(),
            actions=selected, old_log_probs=old.detach(),
            rewards=torch.tensor([values[action] for action in selected.tolist()], device=device),
            group_ids=torch.full((samples,), number, device=device, dtype=torch.long)))
    if not batches:
        raise ValueError("No dispatch groups supplied")
    return {key: torch.cat([batch[key] for batch in batches]) for key in batches[0]}, dict(
        groups=len(events), sampled_actions=len(events) * samples, shared_prefix_verified=True, feedback=feedback)


def binding(saved):
    return digest(_plain({key: value for key, value in saved.items() if key != "binding"}))


def context_binding(data, restored, scorer, cutoffs, binary):
    return dict(actions_sha256=digest(data["actions"]), state_names=data["state_names"],
        nodes_sha256=digest(data["nodes"]), contract_hash=data["contract_hash"],
        runtime_config_sha256=digest(_plain(data["config"])),
        catalog_sha256=digest(_plain(data["catalog"])),
        probe_features_sha256=digest(_plain(dict(keys=scorer.bank["keys"], variant=scorer.variant,
            values=torch.as_tensor(scorer.bank[scorer.variant]), protocol=scorer.bank.get("protocol_hash")))),
        predictor_sha256=restored["predictor"].checkpoint_hash, head_state=scorer.head.state(),
        cutoffs=cutoffs, quality_baseline=data["quality_baseline"],
        binary_sha256=digest(_plain(binary.state_dict())),
        normalizer={key: getattr(restored["normalizer"], key).cpu().clone() for key in ("mean", "std")})


def checkpoint(actor, data, restored, scorer, cutoffs, binary, config, stage, epoch):
    saved = dict(protocol=PROTOCOL, feature_schema=FEATURES, config=config, stage=stage, epoch=epoch,
        training_keys=sorted({key for ep in data["episodes"]["train"] for key in zip(ep["datasets"], ep["request_ids"])}),
        router={key: value.detach().cpu().clone() for key, value in actor.state_dict().items()},
        anchor_strength=dict(getattr(actor, "anchor_strength", {})),
        **context_binding(data, restored, scorer, cutoffs, binary))
    saved["binding"] = binding(saved)
    return saved


def restore(saved, data, restored, scorer, cutoffs, binary, device):
    expected = context_binding(data, restored, scorer, cutoffs, binary)
    if (saved.get("protocol") != PROTOCOL or saved.get("feature_schema") != FEATURES or
            saved.get("binding") != binding(saved) or
            digest(_plain({key: saved.get(key) for key in expected})) != digest(_plain(expected))):
        raise ValueError("Full dispatch checkpoint binding mismatch")
    actor = dispatch_actor(data, saved["config"], device)
    actor.load_state_dict(saved["router"])
    actor.anchor_strength = dict(saved.get("anchor_strength", {}))
    actor.eval()
    return actor


def calibrate_reference_bias(data, restored, scorer, cutoffs, actor, binary, *, candidate=2):
    """Fixed, TRAIN-only coordinate search; no answer information at inference."""
    anchors = reference_rollout(data, data["episodes"]["train"])
    constraint = QualityConstraint(_reference_state(anchors), training_reference="same_stream")
    tasks = sorted(constraint.reference["targets"])
    actor.anchor_strength = {task: 5. for task in tasks}
    def measure():
        rows, _ = rollout(data, restored["predictor"], scorer, cutoffs, restored["normalizer"], actor, binary,
            candidate=candidate)
        value = float(np.mean([reward(row) for row in rows]))
        return constraint.rank(rows, value), rows, dict(strengths=dict(actor.anchor_strength),
            quality=constraint.evaluate(rows), outcome=outcome(rows), mean_reward=value)
    best_rank, best_rows, first = measure()
    best_strength, reports = dict(actor.anchor_strength), [first]
    for task in tasks:
        for strength in (1., 1.5, 2., 3.):
            actor.anchor_strength = dict(best_strength, **{task: strength})
            rank, rows, report = measure()
            reports.append(report)
            print(f"FIT bias calibration {task}={strength} joint={report['outcome']['joint']} "
                f"quality_pass={report['quality']['satisfied']}", flush=True)
            if rank > best_rank:
                best_rank, best_rows, best_strength = rank, rows, dict(actor.anchor_strength)
    actor.anchor_strength = best_strength
    return best_rank, best_rows, reports


def train(data, restored, scorer, cutoffs, binary, config, output, device):
    began = time.perf_counter()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError("Use an empty full-dispatch training directory")
    actor = dispatch_actor(data, config, device)
    predictor, normalizer = restored["predictor"], restored["normalizer"]
    candidate = config.get("candidate", 2)
    anchors = reference_rollout(data, data["episodes"]["train"])
    references = {index: [row for row in anchors if row["episode"] == index]
        for index in range(len(data["episodes"]["train"]))}
    constraint = QualityConstraint(_reference_state(anchors), training_reference="same_stream")
    history = []
    def measure(stage, epoch):
        rows, controller = rollout(data, predictor, scorer, cutoffs, normalizer, actor, binary, candidate=candidate)
        attach_feedback(rows, anchors)
        value = float(np.mean([reward(row) for row in rows]))
        report = dict(stage=stage, epoch=epoch, quality=constraint.evaluate(rows), outcome=outcome(rows), mean_reward=value)
        history.append(report)
        print(f"full-dispatch {stage} epoch={epoch} FIT joint={report['outcome']['joint']}/{len(rows)} "
            f"quality_pass={report['quality']['satisfied']}", flush=True)
        return constraint.rank(rows, value), report, rows, controller
    rank, first, initial_rows, initial_controller = measure("initializer", 0)
    if not first["quality"]["satisfied"]:
        raise ValueError("Fit-rebuilt binary initializer failed original per-task quality reference")
    best_rank, best = rank, checkpoint(actor, data, restored, scorer, cutoffs, binary, config, "initializer", 0)
    selected = select_positions(initial_controller.entries, budget=config["teacher_positions"], seed=config["seed"])
    support = quality_support(data, initial_controller.entries, device)
    def regularize():
        strength = torch.tensor([getattr(actor, "anchor_strength", {}).get(task, 1.)
            for task in support["tasks"]], device=device)[:, None]
        logits = actor(support["states"], support["masks"], logit_bias=support["biases"] * strength)
        return quality_loss(logits, support["scores"], support["tasks"],
            constraint.reference["targets"], constraint.multipliers)
    states, masks, biases, labels, weights, records = [], [], [], [], [], []
    for number, event in enumerate(selected):
        branches, target = exact_branches(data, predictor, scorer, cutoffs, normalizer, actor, binary,
            event, candidate=candidate)
        values = {action: outcome(rows) for action, (rows, _) in branches.items()}
        incumbent = int(target["actions"].item())
        label = teacher_action(values, incumbent, target["legal"])
        states.append(target["states"]); masks.append(target["action_masks"]); biases.append(target["logit_bias"])
        labels.append(label)
        weights.append(max(.05, values[label]["reward"] - min(item["reward"] for item in values.values())))
        records.append(dict(episode=event["episode"], step=event["step"], incumbent=incumbent,
            target=label, branches=values, task=event["task"], request_id=event["request_id"]))
        if (number + 1) % 16 == 0:
            print(f"FIT teacher positions={number + 1}/{len(selected)}", flush=True)
    if not states:
        raise ValueError("No multi-action FIT state for dispatch training")
    batch = dict(states=torch.cat(states), action_masks=torch.cat(masks), logit_bias=torch.cat(biases),
        labels=torch.tensor(labels, device=device), weights=torch.tensor(weights, device=device))
    torch.save(dict(batch={key: value.cpu() for key, value in batch.items()}, records=records,
        fit_only=True, training_keys=best["training_keys"]), output / "teacher.pt")
    weights = batch["weights"] / batch["weights"].mean()
    optimizer = torch.optim.Adam(actor.policy_net.parameters(), lr=config["learning_rate"])
    generator = torch.Generator().manual_seed(config["seed"])
    for epoch in range(1, config["warmstart_epochs"] + 1):
        actor.train()
        for ids in torch.randperm(len(labels), generator=generator).split(config["batch_size"]):
            ids = ids.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = actor(batch["states"][ids], batch["action_masks"][ids], logit_bias=batch["logit_bias"][ids])
            loss = (F.cross_entropy(logits, batch["labels"][ids], reduction="none") * weights[ids]).mean()
            if config.get("quality_regularization", False):
                penalty, gaps = regularize()
                loss = loss + penalty
                for task, gap in gaps.items():
                    constraint.multipliers[task] = min(constraint.maximum,
                        max(0., constraint.multipliers[task] + constraint.learning_rate * gap))
            if not torch.isfinite(loss): raise FloatingPointError("Nonfinite dispatch pretraining loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.policy_net.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
        if epoch % config["checkpoint_every"] == 0 or epoch == config["warmstart_epochs"]:
            rank, report, rows, _ = measure("warmstart", epoch)
            report["loss"] = float(loss.detach())
            report["multipliers"] = dict(constraint.multipliers)
            raw = checkpoint(actor, data, restored, scorer, cutoffs, binary, config, "warmstart", epoch)
            torch.save(raw, output / "raw_warmstart_last.pt")
            if rank > best_rank: best_rank, best = rank, raw
    if config.get("calibrate_reference_bias", False):
        rank, rows, calibrations = calibrate_reference_bias(data, restored, scorer, cutoffs, actor, binary,
            candidate=candidate)
        history.append(dict(stage="fit_bias_calibration", trials=calibrations))
        if rank > best_rank:
            best_rank = rank
            best = checkpoint(actor, data, restored, scorer, cutoffs, binary, config,
                "calibrated_warmstart", config["warmstart_epochs"])
    warmstart = copy.deepcopy(best)
    torch.save(warmstart, output / "warmstart.pt")
    actor.load_state_dict(best["router"])
    actor.anchor_strength = dict(best.get("anchor_strength", {}))
    actor.reference_net.load_state_dict(actor.policy_net.state_dict())
    # Reference-network changes do not alter inference, but must be saved consistently.
    best = checkpoint(actor, data, restored, scorer, cutoffs, binary, config, best["stage"], best["epoch"])
    optimizer = torch.optim.Adam(actor.policy_net.parameters(), lr=config["grpo_learning_rate"])
    rng = np.random.default_rng(config["seed"])
    optimizer_steps = 0
    for epoch in range(1, config["grpo_epochs"] + 1):
        _, controller = rollout(data, predictor, scorer, cutoffs, normalizer, actor, binary, candidate=candidate)
        reachable = [entry for entry in controller.entries if len(entry["legal"]) > 1]
        indices = rng.choice(len(reachable), min(config["groups_per_epoch"], len(reachable)), replace=False)
        events = [(reachable[int(index)]["episode"], reachable[int(index)]["step"]) for index in indices]
        grouped, diagnostics = collect_dispatch_groups(data, predictor, scorer, cutoffs, normalizer,
            actor, binary, events, references, constraint, seed=config["seed"] + epoch * 10000,
            samples=config["group_size"], epsilon=config["epsilon"], candidate=candidate)
        actor.train()
        for _ in range(config["update_epochs"]):
            optimizer.zero_grad(set_to_none=True)
            loss = actor.compute_loss(**grouped, exploration_epsilon=config["epsilon"])["total_loss"]
            if config.get("quality_regularization", False):
                penalty, _ = regularize()
                loss = loss + penalty
            if not torch.isfinite(loss): raise FloatingPointError("Nonfinite dispatch GRPO loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.policy_net.parameters(), 5., error_if_nonfinite=True)
            optimizer.step(); optimizer_steps += 1
        constraint.update(diagnostics.pop("feedback"))
        rank, report, rows, _ = measure("grpo", epoch)
        report.update(grouping=diagnostics, loss=float(loss.detach()), multipliers=dict(constraint.multipliers))
        raw = checkpoint(actor, data, restored, scorer, cutoffs, binary, config, "grpo", epoch)
        torch.save(raw, output / "raw_grpo_last.pt")
        if rank > best_rank: best_rank, best = rank, raw
    torch.save(best, output / "best.pt")
    actor = restore(best, data, restored, scorer, cutoffs, binary, device)
    left, _ = rollout(data, predictor, scorer, cutoffs, normalizer, actor, binary, candidate=candidate)
    loaded = restore(torch.load(output / "best.pt", weights_only=True, map_location="cpu"),
        data, restored, scorer, cutoffs, binary, device)
    right, _ = rollout(data, predictor, scorer, cutoffs, normalizer, loaded, binary, candidate=candidate)
    frozen = [signature(row) for row in left] == [signature(row) for row in right]
    if not frozen: raise ValueError("Frozen dispatch service trace differs")
    import pandas as pd
    pd.DataFrame(left).to_parquet(output / "selected_fit.parquet", index=False)
    report = dict(history=history, optimizer_steps=optimizer_steps, selected_stage=best["stage"],
        selected_epoch=best["epoch"], teacher_positions=len(selected),
        teacher_changed_targets=sum(record["target"] != record["incumbent"] for record in records),
        frozen_match=frozen, elapsed_s=time.perf_counter() - began, fit_only=True)
    report["quality_regularization"] = config.get("quality_regularization", False)
    report["quality_support_occurrences"] = len(support["scores"])
    (output / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return dict(checkpoint=best, warmstart=warmstart, report=report, frozen_match=frozen)
