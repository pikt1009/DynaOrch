"""Immutable model bundle with trajectory-local, causal candidate histories."""
from __future__ import annotations

import copy

import torch

from .residual import (PROTOCOL, ResidualForecaster, inference_batch, base_state_digest,
                       base_predictor_digest, REQUEST_QUALITY_PROTOCOL)
from .train import validate_dataset, observation_mask
from .semantic import validate_semantics, semantic_digest
from ..world_model.replay import sha256


class FrozenNodePredictor:
    def __init__(self, data, dataset_sha256, checkpoint, device='cpu'):
        validate_dataset(data, data['config'])
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        expected = dict(dataset_sha256=dataset_sha256, contract_hash=data['contract_hash'],
            state_names=data['state_names'], actions=data['actions'],
            quality_anchor='unique_training_task_candidate_prevalence',
            prediction_protocol='prior_mean_then_assimilate_telemetry_v1')
        if saved.get('protocol') != PROTOCOL or saved.get('binding') != expected:
            raise ValueError('Frozen predictor hash/topology binding mismatch')
        if saved['model_config'].get('quality_action_dim', 0):
            metadata = saved.get('request_quality_training', {})
            if (metadata.get('protocol') != REQUEST_QUALITY_PROTOCOL
                    or metadata.get('base_state_sha256') != base_state_digest(saved['model'])
                    or metadata.get('base_predictor_sha256') != base_predictor_digest(saved)
                    or saved['model_config']['quality_action_dim'] != len(data['actions'])):
                raise ValueError('Request quality checkpoint base integrity/action binding mismatch')
        self.semantic_bank = saved.get('request_quality_semantics')
        semantic_dimension = saved['model_config'].get('quality_semantic_dim', 0)
        if semantic_dimension or self.semantic_bank is not None:
            if (self.semantic_bank is None or validate_semantics(self.semantic_bank, data) != semantic_dimension
                    or saved.get('request_quality_training', {}).get('semantic_sha256') != semantic_digest(self.semantic_bank)):
                raise ValueError('Semantic checkpoint dimension/content binding mismatch')
            self.semantic_index = {(task, request): row for row, (task, _, request)
                                   in enumerate(self.semantic_bank['keys'])}
        self.data, self.device, self.checkpoint_hash = data, device, sha256(checkpoint)
        self.model = ResidualForecaster(**saved['model_config']).to(device).eval().requires_grad_(False)
        self.model.load_state_dict(saved['model'])
        self.normalization = {k: v.to(device) for k, v in saved['normalization'].items()}
        for key, dim in (('features', saved['model_config']['feature_dim']),
                         ('feedback', saved['model_config']['feedback_dim'])):
            for suffix in ('_mean', '_std'):
                value = self.normalization.get(key+suffix)
                if value is None or value.shape != (dim,) or not torch.isfinite(value).all():
                    raise ValueError('Invalid frozen normalization')
            if (self.normalization[key+'_std'] <= 0).any():
                raise ValueError('Invalid frozen normalization standard deviation')
        if (saved['model_config']['feature_dim'] != len(data['state_names'])+len(data['actions'])+2
                or saved['model_config']['feedback_dim'] != int(observation_mask(data).sum())):
            raise ValueError('Frozen predictor feature dimensions mismatch')
        self.saved_config = saved['config']
        self.reset()

    def reset(self):
        self.h = torch.zeros(1, self.model.hidden_dim, device=self.device)
        self.z = torch.zeros(1, self.model.latent_dim, device=self.device)
        self.pending = None

    def fork(self):
        # Immutable weights/normalization are shared; no mutable queue/history is.
        other = copy.copy(self)
        other.reset()
        return other

    def _candidate_prior(self, session, states):
        if session.actions != self.data['actions'] or session.names != self.data['state_names']:
            raise ValueError('Session predictor action/state contract mismatch')
        state, allowed = states[0], session.mask()
        scenarios = len(states)
        count = len(session.actions)
        estimates = session.env.estimates()
        elapsed = float(state[len(session.nodes)*17])
        baseline = torch.zeros(count, 1)
        for a, item in enumerate(session.actions):
            if item['kind'] == 'reject':
                baseline[a, 0] = elapsed
            elif allowed[a]:
                baseline[a, 0] = estimates[(item['node_index'], item['registry_index'])]
        task = session.env.episode['datasets'][session.env.cursor]
        if task not in self.data['quality_baseline']:
            raise ValueError('No training quality prior for task')
        quality = torch.tensor(self.data['quality_baseline'][task]).reshape(count, 1)
        inputs = inference_batch(states[:, None].expand(-1, count, -1).reshape(scenarios*count, -1),
            torch.eye(count).repeat(scenarios, 1), baseline.repeat(scenarios, 1),
            quality.repeat(scenarios, 1), session.nodes)
        if self.semantic_bank is not None:
            request = session.env.episode['request_ids'][session.env.cursor]
            row = self.semantic_index.get((task, request))
            if row is None:
                raise ValueError('Semantic prompt features missing for current request; no ID-based fallback')
            inputs['request_semantics'] = self.semantic_bank['embeddings'][row].expand(scenarios*count, -1)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        return self.model.prior_step(inputs, self.normalization,
            self.h.expand(scenarios*count, -1), self.z.expand(scenarios*count, -1))

    @torch.no_grad()
    def predict(self, session):
        prior = self._candidate_prior(session, session.state()[None])
        allowed = session.mask()
        self.pending = dict(h=prior['h'].clone(), allowed=allowed.clone())
        return {key: value[:, 0].detach().cpu() for key, value in prior['predictions'].items()
                if key in ('latency_s', 'quality_prob', 'constraint_prob')}

    @torch.no_grad()
    def scenarios(self, session, probabilities):
        """Hypothetical difficulty stresses, never measured probe outcomes or commits."""
        if (probabilities.ndim != 2 or probabilities.shape[1] != 5 or not len(probabilities)
                or not torch.isfinite(probabilities).all() or (probabilities < 0).any()
                or not torch.allclose(probabilities.sum(-1), torch.ones(len(probabilities)), atol=1e-5)):
            raise ValueError('Invalid scenario probabilities')
        states = session.state()[None].repeat(len(probabilities), 1)
        for n in range(len(session.nodes)):
            states[:, n*17+12:n*17+17] = probabilities
        prior = self._candidate_prior(session, states)
        return {key: value[:, 0].detach().cpu().reshape(len(probabilities), len(session.actions))
                for key, value in prior['predictions'].items()
                if key in ('latency_s', 'quality_prob', 'constraint_prob')}

    @torch.no_grad()
    def commit(self, action, feedback):
        if self.pending is None:
            raise RuntimeError('No pending candidate prediction to commit')
        if not isinstance(action, int) or not 0 <= action < len(self.data['actions']) or not self.pending['allowed'][action]:
            raise ValueError('Cannot commit a forbidden action')
        observed = feedback[observation_mask(self.data)].reshape(1, -1).to(self.device)
        if not torch.isfinite(observed).all():
            raise ValueError('Feedback must be finite')
        self.h = self.pending['h'][action:action+1].clone()
        self.z = self.model.posterior_step(self.h, observed, self.normalization)['z'].clone()
        self.pending = None
