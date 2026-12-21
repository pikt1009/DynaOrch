"""Fit-only hindsight diagnostics, never a deployable dispatch policy."""
from __future__ import annotations

from collections import Counter

import numpy as np
import torch

from .probe_risk_grpo import RiskController
from .probe_risk_runtime import risk_rollout
from .routing import reward
from .session import MultiNodeSession, digest


FIELDS = ("joint_action", "probe_status", "used_probe", "probe_s", "quality", "latency_s", "switch_s")


def signature(row):
    return [row.get(key) for key in FIELDS]


def outcome(rows):
    return dict(joint=int(sum(row["joint_satisfied"] for row in rows)),
        quality={task: int(sum(row["quality"] for row in rows if row["dataset"] == task))
            for task in sorted({row["dataset"] for row in rows})},
        reward=float(sum(reward(row) for row in rows)),
        latency_s=float(sum(row["latency_s"] for row in rows)),
        probe_s=float(sum(row["probe_s"] for row in rows)))


def difference(rows, baseline):
    first, second = outcome(rows), outcome(baseline)
    return dict(delta_joint=first["joint"] - second["joint"],
        delta_quality={task: first["quality"][task] - second["quality"][task] for task in second["quality"]},
        delta_reward=first["reward"] - second["reward"],
        delta_latency_s=first["latency_s"] - second["latency_s"],
        delta_probe_s=first["probe_s"] - second["probe_s"])


class RecordingPredictor:
    def __init__(self, base):
        self.base = base

    def fork(self):
        return RecordingPredictor(self.base.fork())

    def predict(self, session):
        forecast = self.base.predict(session)
        session.audit_forecast = {key: value.detach().cpu().clone()
            for key, value in forecast.items() if isinstance(value, torch.Tensor)}
        return forecast

    def commit(self, action, feedback):
        self.base.commit(action, feedback)


def observed_rollout(data, predictor, scorer, cutoffs, actor, normalizer, *, candidate=2,
        episodes=None, intervention=None):
    """Record causal states; optional single legal dispatch override for offline audit."""
    events, matched = [], []
    episode_number = -1
    selected_episodes = data["episodes"]["train"] if episodes is None else episodes
    controller = RiskController(actor, normalizer, sampling=False, seed=0, epsilon=0.)

    class RecordingSession(MultiNodeSession):
        def __init__(self, *args):
            nonlocal episode_number
            super().__init__(*args)
            episode_number += 1
            self.audit_episode = episode_number

        def begin_decision(self, **kwargs):
            gate = super().begin_decision(**kwargs)
            self.audit_probe_status = self.env.probe_status()
            return gate

        def audit_dispatch(self, action):
            allowed = self.mask()
            legal = allowed.nonzero().flatten().tolist()
            cursor, forecast = self.env.cursor, self.audit_forecast
            state = self.state().detach().cpu()
            inputs = dict(state=state.tolist(), forecasts={key: value.tolist() for key, value in forecast.items()})
            task = self.env.episode["datasets"][cursor]
            reference = int(torch.tensor(data["quality_baseline"][task]).masked_fill(~allowed, -torch.inf).argmax())
            phase_entries = [entry for entry in controller.entries
                if entry["episode"] == self.audit_episode and entry["step"] == cursor]
            post_gate = any(entry["phase"] == 1 for entry in phase_entries)
            binary_actions = sorted({reference, candidate} if post_gate else {reference})
            node_ids = sorted({self.actions[index].get("node_index", -1) for index in legal})
            event = dict(episode=self.audit_episode, step=cursor, task=task,
                request_id=self.env.episode["request_ids"][cursor], chosen=action,
                reference=reference, legal=legal, legal_nodes=node_ids, binary_actions=binary_actions,
                probe_completed=cursor in self.env.probed,
                initial_probe_status=self.audit_probe_status,
                cutoff=cutoffs.get(task), deadline_s=float(self.env.episode["context"][cursor, 9]),
                actor_phases=[entry["phase"] for entry in phase_entries],
                forecast_quality=forecast["quality_prob"].tolist(),
                forecast_latency=forecast["latency_s"].tolist(), state_sha256=digest(inputs))
            events.append(event)
            if intervention is not None and (self.audit_episode, cursor) == intervention["target"]:
                override = intervention["action"]
                if override not in legal or intervention["state_sha256"] != event["state_sha256"]:
                    raise ValueError("Dispatch override escaped legal mask or causal state")
                matched.append(True)
                action = override
            return action

    rows = risk_rollout(data, selected_episodes, RecordingPredictor(predictor), scorer, cutoffs,
        candidate=candidate, controller=controller, session_factory=RecordingSession)
    if intervention is not None and len(matched) != 1:
        raise ValueError("Dispatch intervention target was not reached exactly once")
    return rows, events


def select_positions(events, budget=96, seed=20261027):
    """Round-robin causal strata, never selected by hindsight returns or labels."""
    if type(budget) is not int or budget < 1:
        raise ValueError("Positive position budget required")
    pools = {}
    for event in events:
        if len(event["legal"]) > 1:
            key = (event["task"], len(event["legal_nodes"]), event["probe_completed"])
            pools.setdefault(key, []).append(event)
    rng = np.random.default_rng(seed)
    for pool in pools.values():
        rng.shuffle(pool)
    selected = []
    while len(selected) < budget and any(pools.values()):
        for key in sorted(pools):
            if pools[key] and len(selected) < budget:
                selected.append(pools[key].pop())
    return selected


def dispatch_branches(data, predictor, scorer, cutoffs, actor, normalizer, *, events, candidate=2,
        progress=None):
    records = []
    for number, event in enumerate(events):
        episode = data["episodes"]["train"][event["episode"]]
        baseline, observed = observed_rollout(data, predictor, scorer, cutoffs, actor, normalizer,
            episodes=[episode], candidate=candidate)
        local = observed[event["step"]]
        if any(local[key] != event[key] for key in ("state_sha256", "legal", "chosen")):
            raise ValueError("Recorded dispatch state/legal actions do not reproduce")
        for action in event["legal"]:
            if action == event["chosen"]:
                continue
            rows, alternative = observed_rollout(data, predictor, scorer, cutoffs, actor, normalizer,
                episodes=[episode], candidate=candidate, intervention=dict(target=(0, event["step"]),
                    action=action, state_sha256=event["state_sha256"]))
            if ([signature(row) for row in rows[:event["step"]]] !=
                    [signature(row) for row in baseline[:event["step"]]]):
                raise ValueError("Counterfactual prefix changed before dispatch intervention")
            actual, chosen = data["actions"][action], data["actions"][event["chosen"]]
            records.append(dict(episode=event["episode"], step=event["step"], task=event["task"],
                request_id=event["request_id"], action=action, chosen=event["chosen"], legal=event["legal"],
                node_changed=actual.get("node_index") != chosen.get("node_index"),
                model_changed=actual.get("registry_index") != chosen.get("registry_index"),
                policy_accessible=action in event["binary_actions"],
                forecast_quality_delta=event["forecast_quality"][action] - event["forecast_quality"][event["chosen"]],
                forecast_latency_delta=event["forecast_latency"][action] - event["forecast_latency"][event["chosen"]],
                prefix_verified=True, target_state_verified=(alternative[event["step"]]["state_sha256"] == event["state_sha256"]),
                **difference(rows, baseline)))
        if progress is not None:
            progress(number + 1, len(events), len(records))
    return records


def opportunity_summary(records):
    def positions(selected):
        return len({(record["episode"], record["step"]) for record in selected})
    good = [record for record in records if record["delta_joint"] > 0 and
        all(value >= 0 for value in record["delta_quality"].values())]
    return dict(branches=len(records), sampled_positions=positions(records),
        quality_preserving_joint_improving_positions=positions(good),
        node_changing_good_positions=positions([row for row in good if row["node_changed"]]),
        model_changing_good_positions=positions([row for row in good if row.get("model_changed")]),
        outside_binary_policy_good_positions=positions([row for row in good if not row["policy_accessible"]]),
        reward_improving_positions=positions([row for row in records if row["delta_reward"] > 1e-8]),
        diagnostic_only=True, candidate_promoted=False,
        caveat="Overlapping one-step interventions with original continuation; gains cannot be summed into a policy.")


def access_summary(events):
    tasks = {}
    for task in sorted({event["task"] for event in events}):
        group = [event for event in events if event["task"] == task]
        tasks[task] = dict(occurrences=len(group), legal_action_counts=dict(Counter(len(e["legal"]) for e in group)),
            multiple_legal_nodes=sum(len(e["legal_nodes"]) > 1 for e in group),
            no_actor_decision=sum(not e["actor_phases"] for e in group),
            pre_probe_control=sum(0 in e["actor_phases"] for e in group),
            post_probe_control=sum(1 in e["actor_phases"] for e in group),
            physical_probe_status=dict(Counter(e["initial_probe_status"] for e in group)),
            fixed_dispatch=sum(len(e["binary_actions"]) == 1 for e in group))
    return dict(per_task=tasks, scope="causal masks are authorization/residency; binary_actions are current policy reach only")
