"""Matched visual model routing over the recorded RSVQA-LR arrival streams."""
from pathlib import Path
import time

import pandas as pd
import torch

from matched_text import summary
from wmsched_llm.multinode.predictor import FrozenNodePredictor
from wmsched_llm.multinode.residual import pack_batch
from wmsched_llm.multinode.session import MultiNodeSession
from wmsched_llm.routing.grpo import GRPORouter
from wmsched_llm.routing.residency_audit import branch_quality_fits, score_targets
from wmsched_llm.world_model.replay import sha256


METHODS = ('fixed_2b', 'fixed_4b', 'least_loaded', 'analytic_queue_aware', 'world_model_routing')


class VisualRouter:
    def __init__(self, data, dataset, checkpoint):
        self.data = data
        self.model = FrozenNodePredictor(data, sha256(dataset), checkpoint)
        validation = pack_batch(data, 'validation')
        with torch.no_grad():
            predicted = self.model.model(validation, self.model.normalization)['latency_s']
        residual = (validation['latency_s'] - predicted).squeeze(-1)
        decisions = data['batches']['validation']['action'].argmax(-1)
        self.residuals = [residual[decisions == i].sort().values for i in range(2)]
        self.services = torch.cat([ep['inference_s'] for ep in data['episodes']['train']])
        self.future_quality = torch.tensor(data['quality_baseline']['rsvqa_lr'][:2])

    def trajectories(self, session, forecast, generator):
        sample_count, horizon = 32, 4
        base_state = session.state()
        arrival_times = session.env.episode['arrivals']
        cursor = session.env.cursor
        # Estimate near-term spacing solely from already arrived requests.
        start = max(0, cursor - 8)
        if cursor > 0:
            intervals = arrival_times[start:cursor + 1].diff().float()
        else:
            intervals = self.training_intervals
        next_intervals = intervals[torch.randint(len(intervals), (sample_count, horizon - 1), generator=generator)]
        spans = next_intervals.cumsum(1)
        draws = torch.rand(sample_count, generator=generator)
        durations = self.services[torch.randint(len(self.services), (sample_count, horizon - 1), generator=generator)]
        deadline = float(base_state[9])
        work = torch.stack([base_state[1], base_state[18]]).repeat(sample_count, 1)
        values = torch.zeros(len(session.actions))
        for action in session.mask().nonzero().flatten().tolist():
            errors = self.residuals[action]
            latency = (forecast['latency_s'][action] + errors[(draws * len(errors)).long()]).clamp_min(0.01)
            available = work.clone()
            available[:, action] = latency
            times = [latency]
            qualities = [forecast['quality_prob'][action].expand_as(latency)]
            for step in range(horizon - 1):
                elapsed = spans[:, step, None]
                candidates = (available - elapsed).clamp_min(0) + durations[:, step]
                value = self.future_quality * (candidates <= deadline) + 0.5 * self.future_quality - 0.1 * (candidates / deadline).clamp_max(4)
                chosen = value.argmax(1, keepdim=True)
                delivered = candidates.gather(1, chosen)
                available.scatter_(1, chosen, delivered + elapsed)
                times.append(delivered.flatten())
                qualities.append(self.future_quality[chosen.flatten()])
            times = torch.stack(times)
            qualities = torch.stack(qualities)
            reward = (qualities * (times <= deadline) + 0.5 * qualities - 0.1 * (times / deadline).clamp_max(4)).mean()
            tail = torch.sort(times.flatten(), descending=True).values
            count = len(tail) * 0.05
            whole = int(count)
            cvar = (tail[:whole].sum() + (count - whole) * tail[whole]) / count
            values[action] = reward - 0.1 * (cvar / deadline - 1).clamp_min(0)
        return values

    def features(self, session, predictor):
        state = session.state()
        normalized = ((state - self.state_mean) / self.state_std).clamp(-10, 10)
        return torch.cat([normalized, predictor.h.flatten(), predictor.z.flatten()])

    def train(self):
        torch.manual_seed(2026)
        observations = self.data['batches']['train']['state'].flatten(0, 1)
        self.state_mean = observations.mean(0)
        self.state_std = observations.std(0).clamp_min(1e-4)
        self.training_intervals = torch.cat([ep['arrivals'][:-1].diff().float() for ep in self.data['episodes']['train']])
        width = len(self.data['state_names']) + self.model.model.hidden_dim + self.model.model.latent_dim
        actor = GRPORouter(width, len(self.data['actions']), hidden_dim=32)
        generator = torch.Generator().manual_seed(2026)
        states, masks, actions, targets = [], [], [], []
        for episode in self.data['episodes']['train']:
            session = MultiNodeSession(episode, self.data['catalog'], self.data['nodes'], self.data['config'])
            predictor = self.model.fork()
            while not session.env.done:
                session.begin_decision(enable_probe=False)
                forecast = predictor.predict(session)
                values = self.trajectories(session, forecast, generator)
                legal = session.mask().nonzero().flatten()
                states.append(self.features(session, predictor).expand(len(legal), -1))
                masks.append(session.mask().expand(len(legal), -1))
                actions.append(legal)
                targets.append(values[legal])
                action = int(legal[torch.randint(len(legal), (1,), generator=generator)])
                session.step(action)
                predictor.commit(action, session.feedback())
            session.env.drain()
        optim = torch.optim.Adam(actor.policy_net.parameters(), lr=0.001)
        for _ in range(6):
            for groups in torch.randperm(len(states), generator=generator).split(64):
                x, mask, a, scores = (torch.cat([items[i] for i in groups]) for items in (states, masks, actions, targets))
                group_ids = torch.arange(len(groups)).repeat_interleave(2)
                with torch.no_grad():
                    logprob = actor(x, mask).log_softmax(-1).gather(1, a[:, None]).flatten()
                for _ in range(2):
                    loss = actor.compute_loss(x, a, mask, scores, group_ids, logprob)['total_loss']
                    if not torch.isfinite(loss):
                        raise ValueError('Nonfinite proposal loss')
                    optim.zero_grad()
                    loss.backward()
                    optim.step()
        self.actor = actor.eval().requires_grad_(False)
        return len(states)

    def choose(self, session, predictor, generator):
        forecast = predictor.predict(session)
        ranked, _ = self.actor.select_top_k(self.features(session, predictor)[None], session.mask()[None], k=3)
        values = self.trajectories(session, forecast, generator)
        return int(ranked[0][values[ranked[0]].argmax()])


def replay(data, traces, router, method):
    decisions = []
    fits = branch_quality_fits(data, data['config']['quality_ridge'])
    for trace, episode in traces.items():
        session = MultiNodeSession(episode, data['catalog'], data['nodes'], data['config'])
        predictor = router.model.fork() if method == 'world_model_routing' else None
        generator = torch.Generator().manual_seed(2026)
        while not session.env.done:
            start = time.perf_counter()
            session.begin_decision(enable_probe=False)
            estimates = session.env.estimates()
            if predictor is not None:
                action = router.choose(session, predictor, generator)
            elif method == 'fixed_2b':
                action = 0
            elif method == 'fixed_4b':
                action = 1
            elif method == 'least_loaded':
                action = min(range(2), key=lambda i: (float(session.env.node_state(i)[1]), estimates[(i, i)], i))
            elif method == 'analytic_queue_aware':
                scores, _, _ = score_targets(session.env, fits, data['config'])
                action = max(range(2), key=lambda i: (scores[(i, i)], -i))
            else:
                raise ValueError(method)
            decision_ms = (time.perf_counter() - start) * 1000
            row = session.step(action)
            if predictor is not None:
                predictor.commit(action, session.feedback())
            decisions.append(dict(row, episode=trace, method=method, load=episode['offered_load'], decision_ms=decision_ms))
        session.env.drain()
    return pd.DataFrame(decisions)


def main():
    torch.set_num_threads(2)
    dataset = Path('visual42_official_replay.pt')
    data = torch.load(dataset, weights_only=True)
    traces = torch.load('visual42_official_eval_traces.pt', weights_only=True)
    router = VisualRouter(data, dataset, Path('visual42_residual/best.pt'))
    groups = router.train()
    print('GRPO training groups', groups, flush=True)
    torch.save(router.actor.state_dict(), 'visual42_grpo.pt')
    records = [replay(data, traces, router, method) for method in METHODS]
    table = []
    for method, rows in zip(METHODS, records, strict=True):
        table.append(dict(method=method, load='all', **summary(rows, records[0]), paper_qualified=False))
        for load in sorted(rows.load.unique()):
            table.append(dict(method=method, load=load,
                              **summary(rows[rows.load == load], records[0][records[0].load == load]),
                              paper_qualified=False))
    pd.concat(records).to_parquet('visual42_decisions.parquet', index=False)
    pd.DataFrame(table).to_csv('visual42_pilot_metrics.csv', index=False)
    print(pd.DataFrame(table).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
