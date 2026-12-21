"""Finite-history arrival RSSM and parameter-matched, same-history MLP."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


CONTINUOUS = [0, 2, 3, 4]


class ArrivalModel(nn.Module):
    def __init__(self, *, kind='rssm', history=8, hidden=32, latent=8, mlp_width=None,
                 training_protocol='legacy'):
        super().__init__()
        if kind not in ('rssm', 'rssm_reset', 'mlp') or min(history, hidden, latent) < 1:
            raise ValueError('Invalid arrival model architecture')
        self.kind, self.history, self.hidden, self.latent = kind, history, hidden, latent
        if training_protocol not in ('legacy', 'physical_reconstruction_v1'):
            raise ValueError('Invalid training_protocol')
        self.training_protocol = training_protocol
        for name, value in dict(mean=torch.zeros(10), std=torch.ones(10),
                                minimum=torch.zeros(10), maximum=torch.full((10,), 20.)).items():
            self.register_buffer(name, value)
        if training_protocol != 'legacy':
            self.register_buffer('interval_std_s', torch.tensor(1.))
        if kind == 'mlp':
            width = mlp_width or matched_arrival_width(history=history, hidden=hidden, latent=latent,
                                                      training_protocol=training_protocol)
            self.head = nn.Sequential(nn.Linear(history*11, width), nn.SiLU(), nn.Linear(width, 10))
            if training_protocol != 'legacy':
                self.reconstruction_head = nn.Linear(width, 10)
        else:
            self.transition = nn.GRUCell(latent, hidden)
            self.prior = nn.Linear(hidden, 2*latent)
            self.posterior = nn.Sequential(nn.Linear(hidden+10, hidden), nn.SiLU(), nn.Linear(hidden, 2*latent))
            self.head = nn.Sequential(nn.Linear(hidden+latent, hidden), nn.SiLU(), nn.Linear(hidden, 10))
        nn.init.normal_(self.head[-1].weight, std=.01)
        nn.init.zeros_(self.head[-1].bias)

    def scaling(self):
        keys = ['mean', 'std', 'minimum', 'maximum']
        if self.training_protocol != 'legacy':
            keys.append('interval_std_s')
        return {key: getattr(self, key) for key in keys}

    def set_scaling(self, scaling):
        if (set(scaling) != set(self.scaling()) or any(v.shape != getattr(self, k).shape or not torch.isfinite(v).all()
                for k, v in scaling.items()) or (scaling['std'] <= 0).any()
                or ('interval_std_s' in scaling and scaling['interval_std_s'] <= 0)
                or (scaling['minimum'] > scaling['maximum']).any()):
            raise ValueError('Invalid training scaling')
        for key, value in scaling.items():
            getattr(self, key).copy_(value.to(getattr(self, key)))

    def _normalize(self, values):
        return ((values-self.mean)/self.std).clamp(-10., 10.)

    def _decode(self, raw):
        continuous = raw*self.std+self.mean
        continuous = torch.maximum(torch.minimum(continuous, self.maximum), self.minimum).clamp_min(0.)
        # Deadline is positive even when a synthetic test uses default scaling.
        deadline = continuous[..., 4:5].clamp_min(1e-4)
        task = raw[..., 1:2].sigmoid().clamp(self.minimum[1], self.maximum[1])
        return torch.cat((continuous[..., :1], task,
                          continuous[..., 2:4], deadline, raw[..., 5:].softmax(-1)), -1)

    @staticmethod
    def _distribution(raw):
        mean, std = raw.chunk(2, -1)
        return mean, F.softplus(std.clamp(-10., 10.))+1e-4

    def forward(self, history, mask, *, steps=3):
        if (history.ndim != 3 or history.shape[1:] != (self.history, 10)
                or mask.shape != history.shape[:2] or mask.dtype != torch.bool
                or not mask.any(-1).all() or steps < 1 or not torch.isfinite(history).all()):
            raise ValueError('Invalid causal model history/mask/horizon')
        if (mask[:, :-1] & ~mask[:, 1:]).any():
            raise ValueError('History masks must be contiguous observed suffixes')
        x = self._normalize(history).masked_fill(~mask[..., None], 0.)
        predictions, reconstructions, kl = [], [], history.new_zeros(())
        if self.kind == 'mlp':
            current, current_mask = history, mask
            for _ in range(steps):
                normalized = self._normalize(current).masked_fill(~current_mask[..., None], 0.)
                inp = torch.cat((normalized, current_mask[..., None].float()), -1).flatten(1)
                pred = self._decode(self.head(inp))
                predictions.append(pred)
                current = torch.cat((current[:, 1:], pred[:, None]), 1)
                current_mask = torch.cat((current_mask[:, 1:], torch.ones_like(current_mask[:, :1])), 1)
            if self.training_protocol != 'legacy':
                # Same causal prefix as the filter, with a separate observation decoder.
                for t in range(self.history):
                    prefix = torch.zeros_like(x)
                    prefix_mask = torch.zeros_like(mask)
                    prefix[:, -(t+1):], prefix_mask[:, -(t+1):] = x[:, :t+1], mask[:, :t+1]
                    inp = torch.cat((prefix, prefix_mask[..., None].float()), -1).flatten(1)
                    reconstructions.append(self._decode(self.reconstruction_head(self.head[:2](inp))))
        else:
            h, z = history.new_zeros(len(history), self.hidden), history.new_zeros(len(history), self.latent)
            for t in range(self.history):
                if self.kind == 'rssm_reset':
                    h, z = torch.zeros_like(h), torch.zeros_like(z)
                updated = self.transition(z, h)
                pm, ps = self._distribution(self.prior(updated))
                qm, qs = self._distribution(self.posterior(torch.cat((updated, x[:, t]), -1)))
                divergence = (torch.log(ps/qs)+(qs.square()+(qm-pm).square())/(2*ps.square())-.5).sum(-1)
                kl = kl+(divergence*mask[:, t]).sum()
                next_z = qm+qs*torch.randn_like(qm) if self.training else qm
                h = torch.where(mask[:, t, None], updated, h)
                z = torch.where(mask[:, t, None], next_z, z)
                if self.training_protocol != 'legacy':
                    reconstructions.append(self._decode(self.head(torch.cat((h, z), -1))))
            kl = kl/mask.sum()
            for _ in range(steps):
                h = self.transition(z, h)
                z, _ = self._distribution(self.prior(h))
                predictions.append(self._decode(self.head(torch.cat((h, z), -1))))
        result = dict(predictions=torch.stack(predictions, 1), kl=kl)
        if self.training_protocol != 'legacy':
            result.update(reconstruction=torch.stack(reconstructions, 1), training_protocol=self.training_protocol)
        return result


def matched_arrival_width(*, history=8, hidden=32, latent=8, training_protocol='legacy'):
    reference = ArrivalModel(kind='rssm', history=history, hidden=hidden, latent=latent,
                             training_protocol=training_protocol)
    parameters = sum(p.numel() for p in reference.parameters())
    extra = 10 if training_protocol != 'legacy' else 0
    return max(1, round((parameters-10-extra)/(history*11+11+extra)))


def physical_descriptor_loss(pred, target, scaling):
    """Proper squared error in physical seconds; other targets retain their units."""
    scale = scaling['interval_std_s'].to(pred).clamp_min(.1)
    interval = ((pred[..., 0].expm1()-target[..., 0].expm1())/scale).square().mean()
    indices = [2, 3, 4]
    continuous = F.smooth_l1_loss(pred[..., indices]/scaling['std'].to(pred)[indices],
                                target[..., indices]/scaling['std'].to(pred)[indices])
    task = F.binary_cross_entropy(pred[..., 1].clamp(1e-6, 1-1e-6), target[..., 1])
    difficulty = F.kl_div(pred[..., 5:].clamp_min(1e-8).log(), target[..., 5:], reduction='batchmean')
    return interval+continuous+task+difficulty


def arrival_loss(output, targets, valid, scaling, *, beta=.001, observed=None,
                 observed_mask=None, reconstruction_weight=1.):
    pred = output['predictions']
    if targets.shape != pred.shape or valid.shape != pred.shape[:2] or valid.dtype != torch.bool:
        raise ValueError('Invalid future supervision mask')
    if not valid.any() and output.get('training_protocol') != 'physical_reconstruction_v1':
        return pred.sum()*0.+beta*output['kl']
    p, y = pred[valid], targets[valid]
    if not torch.isfinite(y).all():
        raise ValueError('Nonfinite observed future target')
    if output.get('training_protocol') == 'physical_reconstruction_v1':
        if (observed is None or observed_mask is None or observed.shape != output['reconstruction'].shape
                or observed_mask.shape != observed.shape[:2] or observed_mask.dtype != torch.bool
                or not observed_mask.any() or not torch.isfinite(observed[observed_mask]).all()
                or reconstruction_weight < 0):
            raise ValueError('Finite masked causal observations required for reconstruction')
        reconstruction = physical_descriptor_loss(output['reconstruction'][observed_mask],
                                                  observed[observed_mask], scaling)
        future = physical_descriptor_loss(p, y, scaling) if valid.any() else pred.sum()*0.
        return future+reconstruction_weight*reconstruction+beta*output['kl']
    std = scaling['std'].to(pred)[CONTINUOUS]
    continuous = F.smooth_l1_loss(p[:, CONTINUOUS]/std, y[:, CONTINUOUS]/std)
    task = F.binary_cross_entropy(p[:, 1].clamp(1e-6, 1-1e-6), y[:, 1])
    difficulty = F.kl_div(p[:, 5:].clamp_min(1e-8).log(), y[:, 5:], reduction='batchmean')
    return continuous+task+difficulty+beta*output['kl']
