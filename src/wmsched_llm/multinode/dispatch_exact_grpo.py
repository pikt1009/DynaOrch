"""Opt-in exact-action GRPO for the small, masked dispatch action space.

Counterfactual returns are TRAIN replay supervision, not inference features.
Enumerating legal actions replaces duplicate Monte Carlo draws; PPO clipping,
policy-relative advantages and the frozen-reference KL remain policy optimization.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from .alignment import reference_rollout
from .full_dispatch import rollout
from .full_dispatch_train import checkpoint, restore, exact_branches, collect_dispatch_groups
from .probe_risk_grpo import attach_feedback, _reference_state
from .probe_risk_opportunity import outcome, signature
from .routing import reward, training_returns
from .service_quality import QualityConstraint


def relative_advantages(rewards, groups, weights):
    if (rewards.ndim != 1 or rewards.shape != groups.shape or rewards.shape != weights.shape
            or not len(rewards) or not torch.isfinite(rewards).all()
            or not torch.isfinite(weights).all() or (weights <= 0).any()):
        raise ValueError("Finite rewards and positive group probability weights required")
    centered = torch.zeros_like(rewards)
    for gid in groups.unique():
        mask = groups == gid
        if not torch.isclose(weights[mask].sum(), weights.new_tensor(1.), atol=1e-5):
            raise ValueError("Each exact action group must have probability mass one")
        centered[mask] = rewards[mask] - (weights[mask] * rewards[mask]).sum()
    # One scale for the batch: do not turn tiny latency gaps into unit advantages.
    scale = ((weights * centered.square()).sum() / len(groups.unique())).sqrt().clamp_min(1e-6)
    return (centered / scale).detach()


def exact_loss(actor, batch):
    weights, groups = batch["behavior_weights"], batch["group_ids"]
    for gid in groups.unique():
        selected = groups == gid
        legal = batch["action_masks"][selected][0].nonzero().flatten()
        actions = batch["actions"][selected]
        if (len(actions) != len(legal) or not torch.equal(actions.sort().values, legal) or
                any(not torch.equal(batch[key][selected], batch[key][selected][:1].expand_as(batch[key][selected]))
                    for key in ("states", "action_masks", "logit_bias"))):
            raise ValueError("Each group must enumerate exact legal actions at one shared state")
    if not torch.allclose(weights, batch["old_log_probs"].exp(), atol=1e-6, rtol=1e-5):
        raise ValueError("Behavior weights differ from saved old policy probabilities")
    advantage = relative_advantages(batch["rewards"], groups, weights)
    logits = actor(batch["states"], batch["action_masks"], logit_bias=batch["logit_bias"])
    logs = logits.log_softmax(-1)
    action_logs = logs.gather(1, batch["actions"][:, None]).flatten()
    ratio = (action_logs - batch["old_log_probs"]).exp()
    surrogate = torch.minimum(ratio * advantage,
        ratio.clamp(1 - actor.clip_ratio, 1 + actor.clip_ratio) * advantage)
    group_count = len(groups.unique())
    policy_loss = -(weights * surrogate).sum() / group_count
    with torch.no_grad():
        reference = actor._residual_logits(actor.reference_net(batch["states"]))
        reference = ((reference + batch["logit_bias"]) / actor.policy_temperature).masked_fill(
            batch["action_masks"] == 0, -torch.inf).softmax(-1)
    probability = logits.softmax(-1)
    kl_rows = (probability * (probability.clamp_min(1e-8).log()
        - reference.clamp_min(1e-8).log())).sum(-1)
    kl = (weights * kl_rows).sum() / group_count
    return dict(total_loss=policy_loss + actor.kl_coef * kl, policy_loss=policy_loss,
        reference_kl=kl, advantage_abs_mean=advantage.abs().mean(),
        clip_fraction=(weights * ((ratio - 1).abs() > actor.clip_ratio)).sum() / group_count)


def collect_exact_groups(data, predictor, scorer, cutoffs, normalizer, actor, binary,
        events, references, constraint, *, candidate=2):
    device = next(actor.parameters()).device
    batches, spreads = [], []
    for number, (episode, step) in enumerate(events):
        if (type(episode) is not int or type(step) is not int or
                not 0 <= episode < len(data["episodes"]["train"]) or
                not 0 <= step < len(data["episodes"]["train"][episode]["request_ids"])):
            raise ValueError("Exact GRPO requires a reachable FIT event")
        branches, target = exact_branches(data, predictor, scorer, cutoffs, normalizer,
            actor, binary, dict(episode=episode, step=step), candidate=candidate)
        actions = torch.tensor(sorted(branches), device=device)
        count = len(actions)
        with torch.no_grad():
            logs = actor(target["states"], target["action_masks"],
                logit_bias=target["logit_bias"]).log_softmax(-1)[0, actions]
        returns = []
        for action in actions.tolist():
            rows = branches[action][0]
            attach_feedback(rows, references[episode])
            returns.append(training_returns(rows, credit="return_to_go", quality_constraint=constraint)[step])
        spreads.append(max(returns) - min(returns))
        batches.append(dict(states=target["states"].expand(count, -1).clone(),
            action_masks=target["action_masks"].expand(count, -1).clone(),
            logit_bias=target["logit_bias"].expand(count, -1).clone(), actions=actions,
            old_log_probs=logs.detach(), behavior_weights=logs.exp().detach(),
            rewards=torch.tensor(returns, device=device),
            group_ids=torch.full((count,), number, device=device, dtype=torch.long)))
        if (number + 1) % 8 == 0:
            print(f"Exact FIT counterfactual groups={number + 1}/{len(events)}", flush=True)
    if not batches:
        raise ValueError("Exact GRPO requires reachable FIT groups")
    return {key: torch.cat([b[key] for b in batches]) for key in batches[0]}, dict(
        groups=len(events), unique_actions=sum(len(b["actions"]) for b in batches),
        varying_groups=sum(value > 1e-8 for value in spreads),
        return_spread=spreads, shared_prefix_verified=True, duplicate_action_draws=0)


def acceptable(proposed, incumbent):
    return (proposed["joint"] >= incumbent["joint"]
        and all(proposed["quality"][task] >= n for task, n in incumbent["quality"].items())
        and proposed["reward"] > incumbent["reward"] + 1e-9)


def finetune(data, restored, scorer, cutoffs, binary, actor, config, output, device, *, method="exact"):
    if method not in ("exact", "legacy"):
        raise ValueError("Unknown dispatch GRPO method")
    training_seed = config.get("training_seed", config["seed"])
    if type(training_seed) is not int or not 0 <= training_seed < 2**32:
        raise ValueError("Invalid optimization training seed")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    began = time.perf_counter()
    predictor, norm = restored["predictor"], restored["normalizer"]
    anchors = reference_rollout(data, data["episodes"]["train"])
    refs = {i: [r for r in anchors if r["episode"] == i] for i in range(len(data["episodes"]["train"]))}
    constraint = QualityConstraint(_reference_state(anchors), training_reference="same_stream")
    actor.reference_net.load_state_dict(actor.policy_net.state_dict())
    def measure():
        rows, controller = rollout(data, predictor, scorer, cutoffs, norm, actor, binary,
            candidate=config.get("candidate", 2))
        attach_feedback(rows, anchors)
        return rows, controller, outcome(rows)
    rows, controller, best_outcome = measure()
    if not constraint.evaluate(rows)["satisfied"]:
        raise ValueError("Warmstart does not satisfy frozen FIT task quality")
    starting = copy.deepcopy(best_outcome)
    torch.save(checkpoint(actor, data, restored, scorer, cutoffs, binary, config,
        "calibrated_warmstart", 0), output / "warmstart.pt")
    pd.DataFrame(rows).to_parquet(output / "warmstart_fit.parquet", index=False)
    optimizer = torch.optim.Adam(actor.policy_net.parameters(), lr=config["grpo_learning_rate"])
    rng = np.random.default_rng(training_seed)
    history, steps, accepted_count = [], 0, 0
    for epoch in range(1, config["grpo_epochs"] + 1):
        epoch_started = time.perf_counter()
        print(f"{method} GRPO epoch={epoch} collecting FIT groups", flush=True)
        reachable = [e for e in controller.entries if len(e["legal"]) > 1]
        ids = rng.choice(len(reachable), min(config["groups_per_epoch"], len(reachable)), replace=False)
        events = [(reachable[int(i)]["episode"], reachable[int(i)]["step"]) for i in ids]
        before = copy.deepcopy(actor.policy_net.state_dict())
        opt_before = copy.deepcopy(optimizer.state_dict())
        if method == "exact":
            batch, grouping = collect_exact_groups(data, predictor, scorer, cutoffs, norm,
                actor, binary, events, refs, constraint, candidate=config.get("candidate", 2))
        else:
            batch, grouping = collect_dispatch_groups(data, predictor, scorer, cutoffs, norm,
                actor, binary, events, refs, constraint, seed=training_seed + epoch * 10000,
                samples=config["group_size"], epsilon=config["epsilon"], candidate=config.get("candidate", 2))
            grouping.pop("feedback")
        for _ in range(config["update_epochs"]):
            optimizer.zero_grad(set_to_none=True)
            losses = (exact_loss(actor, batch) if method == "exact" else
                actor.compute_loss(**batch, exploration_epsilon=config["epsilon"]))
            loss = losses["total_loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite corrected dispatch GRPO loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.policy_net.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            steps += 1
        proposal = copy.deepcopy(actor.policy_net.state_dict())
        torch.save(checkpoint(actor, data, restored, scorer, cutoffs, binary, config,
            "unaccepted_" + method + "_grpo", epoch), output / "raw_proposal_last.pt")
        trials, chosen = [], None
        # Transactional TRAIN-only policy line search; failed proposals never become
        # the next behavior policy. Same schedule for the sampled-objective control.
        for fraction in (1., .5, .25, .125):
            actor.policy_net.load_state_dict({k: before[k] + fraction * (proposal[k] - before[k]) for k in before})
            proposed_rows, proposed_controller, value = measure()
            safe = acceptable(value, best_outcome) and constraint.evaluate(proposed_rows)["satisfied"]
            trials.append(dict(fraction=fraction, outcome=value, accepted=safe))
            if safe:
                chosen = (proposed_rows, proposed_controller, value, fraction)
                break
        if chosen is None:
            actor.policy_net.load_state_dict(before)
            optimizer.load_state_dict(opt_before)
        else:
            rows, controller, best_outcome, fraction = chosen
            accepted_count += 1
            if fraction != 1.:
                # Adam moments belong to the full proposal, not the interpolated policy.
                optimizer = torch.optim.Adam(actor.policy_net.parameters(), lr=config["grpo_learning_rate"])
        # Update once from accepted causal deployment, not duplicated sampled episodes.
        constraint.update(rows)
        report = dict(epoch=epoch, accepted=chosen is not None, outcome=copy.deepcopy(best_outcome),
            trials=trials, grouping=grouping, multipliers=dict(constraint.multipliers),
            losses={k: float(v.detach()) for k, v in losses.items()},
            elapsed_s=time.perf_counter() - epoch_started)
        history.append(report)
        (output / "progress.json").write_text(json.dumps(dict(history=history,
            fit_only=True, check_scored=False), indent=2), encoding="utf-8")
        print(f"{method} GRPO epoch={epoch} FIT joint={best_outcome['joint']}/{len(rows)} "
            f"accepted={chosen is not None} quality={best_outcome['quality']}", flush=True)
    stage = "exact_grpo" if accepted_count and method == "exact" else "sampled_grpo" if accepted_count else "calibrated_warmstart"
    saved = checkpoint(actor, data, restored, scorer, cutoffs, binary, config, stage, config["grpo_epochs"])
    torch.save(saved, output / "best.pt")
    loaded = restore(torch.load(output / "best.pt", weights_only=True, map_location="cpu"),
        data, restored, scorer, cutoffs, binary, device)
    frozen_rows, _ = rollout(data, predictor, scorer, cutoffs, norm, loaded, binary,
        candidate=config.get("candidate", 2))
    if [signature(r) for r in rows] != [signature(r) for r in frozen_rows]:
        raise ValueError("Corrected GRPO frozen FIT trace differs")
    pd.DataFrame(rows).to_parquet(output / "selected_fit.parquet", index=False)
    report = dict(method=method, start=starting, final=best_outcome, history=history,
        training_seed=training_seed, partition_seed=config["seed"],
        fit_only=True, check_scored=False, external_scored=False, reserved_scored=False,
        accepted_updates=accepted_count, optimizer_steps=steps, frozen_match=True,
        elapsed_s=time.perf_counter() - began, paper_qualified=False,
        quality=constraint.evaluate(rows), selected_stage=stage,
        limitations=["TRAIN policy line search; not held-out evidence", "frozen historically exposed upstream",
            "logical-node replay, not physical deployment", "no additional probe benefit established"])
    report["grpo_joint_gain"] = best_outcome["joint"] - starting["joint"]
    report["additional_fit_benefit"] = report["grpo_joint_gain"] > 0 and accepted_count > 0
    (output / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
