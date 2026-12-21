import copy

import pytest
import torch

from tests.test_multinode_residual import prepared


def test_future_windows_stop_at_episode_boundary_and_preserve_prefix():
    from wmsched_llm.multinode.load_data import forecast_windows
    episodes = prepared()['episodes']['train']
    batch = forecast_windows(episodes, history=3, horizon=3)
    length = len(episodes[0]['context'])
    assert batch['history'].shape == (sum(len(e['context']) for e in episodes), 3, 10)
    assert batch['target_mask'][length-1].sum() == 0
    assert batch['target_mask'][length-2].sum() == 1
    assert batch['history_mask'][0].tolist() == [False, False, True]
    changed = copy.deepcopy(episodes)
    changed[0]['context'][1:, 7:9] += 50
    other = forecast_windows(changed, history=3, horizon=3)
    assert torch.equal(batch['history'][0], other['history'][0])
    assert not torch.equal(batch['targets'][0], other['targets'][0])


def test_observed_request_never_reads_future_or_outcome_fields():
    from wmsched_llm.multinode.load_data import observed_request
    from wmsched_llm.multinode.session import MultiNodeSession
    data = prepared()
    ep = data['episodes']['validation'][0]
    altered = copy.deepcopy(ep)
    altered['context'][1:, 7:9] *= 2
    altered['quality'].zero_()
    altered['inference_s'] *= 100
    altered['stage2_probabilities'] = altered['stage2_probabilities'].roll(1, -1)
    results = []
    for episode in (ep, altered):
        s = MultiNodeSession(episode, data['catalog'], data['nodes'], data['config'])
        results.append(observed_request(s))
    assert torch.equal(*results)


def test_invalid_arrivals_and_train_only_scaling():
    from wmsched_llm.multinode.load_data import forecast_windows, fit_scaling
    data = prepared()
    train = forecast_windows(data['episodes']['train'], history=3, horizon=3)
    scale = fit_scaling(train)
    assert scale['mean'].shape == (10,) and (scale['std'] > 0).all()
    data['episodes']['validation'][0]['context'][:, 7:9] += 100
    again = fit_scaling(forecast_windows(data['episodes']['train'], history=3, horizon=3))
    assert all(torch.equal(scale[k], again[k]) for k in scale)
    bad = copy.deepcopy(data['episodes']['train'])
    bad[0]['arrivals'][1] = bad[0]['arrivals'][0] - 1
    with pytest.raises(ValueError, match='arrival'):
        forecast_windows(bad, history=3, horizon=3)
