import pytest
import torch


def test_train_threshold_uses_distinct_support_and_nonnegative_quality():
    from wmsched_llm.multinode.difficulty_frontier import choose_threshold

    keys = {('gsm8k', str(i)) for i in range(25)}
    rows = [dict(task='gsm8k', request=str(i), easy_probability=.75 if i < 20 else .3,
        delta=0 if i < 20 else -1, eligible=True) for i in range(25)]
    assert choose_threshold(rows, 'gsm8k', keys)['threshold'] == .4
    duplicated = rows[:20] * 3 + rows[20:]
    assert choose_threshold(duplicated, 'gsm8k', keys)['distinct_requests'] == 20
    with pytest.raises(ValueError, match='TRAIN'):
        choose_threshold(rows + [dict(rows[0], request='sealed')], 'gsm8k', keys)


def test_loss_only_candidates_leave_reference_unchanged():
    from wmsched_llm.multinode.difficulty_frontier import choose_action, choose_threshold

    keys = {('mbpp', str(i)) for i in range(30)}
    rows = [dict(task='mbpp', request=str(i), easy_probability=.8,
        delta=-1 if i == 0 else 0, eligible=True) for i in range(30)]
    assert choose_threshold(rows, 'mbpp', keys)['threshold'] is None
    mask = torch.tensor([True, False, True, True, False])
    assert choose_action('mbpp', .9, mask, 3, {'mbpp': None}) == 3
    assert choose_action('mbpp', .9, mask, 3, {'mbpp': .7}) == 2
    mask[2] = False
    assert choose_action('mbpp', .9, mask, 3, {'mbpp': .7}) == 3
