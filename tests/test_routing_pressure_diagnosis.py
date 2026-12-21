import itertools

import pytest
import torch

from analysis.diagnose_routing_pressure import optimal_joint_actions
from tests.test_routing_replay import catalog, episode
from wmsched_llm.routing.replay import RoutingEnvironment


@pytest.mark.parametrize('seed', range(5))
def test_offline_joint_dp_matches_exhaustive_enumeration(seed):
    torch.manual_seed(seed)
    ep, spec = episode(), catalog()
    spec['memory_budget_mb'] = 4000.
    ep['inference_s'] = .1 + torch.rand(3, 2) * 4
    ep['quality'] = torch.randint(0, 2, (3, 2)).float()
    best = 0
    for actions in itertools.product(range(2), repeat=3):
        env = RoutingEnvironment(ep, spec)
        count = sum(int(env.step(action)['joint_satisfied']) for action in actions)
        best = max(best, count)
    actions, maximum = optimal_joint_actions(ep, spec)
    env = RoutingEnvironment(ep, spec)
    assert sum(int(env.step(action)['joint_satisfied']) for action in actions) == maximum == best


def test_offline_dp_respects_memory_and_configuration_overhead():
    ep, spec = episode(), catalog()
    ep['context'][:, 9] = .5
    ep['inference_s'][:] = .1
    ep['quality'][:] = 1.
    spec['load_s'][:] = 1.
    spec['switch_s'][:] = 1.
    actions, maximum = optimal_joint_actions(ep, spec)
    assert actions == [0, 0, 0]
    assert maximum == 1


def test_no_correct_candidate_cannot_be_counted_as_joint_success():
    ep, spec = episode(), catalog()
    ep['quality'][:] = 0
    _, maximum = optimal_joint_actions(ep, spec)
    assert maximum == 0
