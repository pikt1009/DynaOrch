import pytest

from wmsched_llm.orchestration.slow import SlowOrchestrator


def test_slow_residency_enforces_each_node_not_only_global_budget():
    slow = SlowOrchestrator(max_memory_mb=12., node_memory_budgets_mb={'left': 6., 'right': 6.})
    pool = [dict(instance_key='a', node_id='left', memory_mb=4., quality=1.),
            dict(instance_key='b', node_id='left', memory_mb=4., quality=1.),
            dict(instance_key='c', node_id='right', memory_mb=5., quality=1.)]
    selected = slow.plan_residency({}, pool, set())
    assert len(selected.instances & {'a', 'b'}) == 1
    assert 'c' in selected.instances
    assert selected.node_memory_usage == {'left': 4., 'right': 5.}
    assert selected.memory_usage == 9.


def test_unknown_node_and_negative_memory_are_rejected():
    slow = SlowOrchestrator(node_memory_budgets_mb={'left': 6.})
    for node, memory in [('unknown', 1.), ('left', -1.)]:
        with pytest.raises(ValueError):
            slow.plan_residency({}, [dict(instance_key='x', node_id=node, memory_mb=memory)], set())


def test_replacement_checks_old_plus_new_peak_before_backend_load():
    from tests.test_slow_orchestration import Backend
    backend = Backend()
    slow = SlowOrchestrator(max_memory_mb=12., node_memory_budgets_mb={'left': 6.}, backend=backend)
    pool = [dict(instance_key='old', node_id='left', memory_mb=4., quality=.1),
            dict(instance_key='new', node_id='left', memory_mb=4., quality=1.)]
    target = slow.plan_residency({}, pool, {'old'})
    with pytest.raises(ValueError, match='peak'):
        slow.execute_deployment(target, {'old'})
    assert not backend.calls


def test_failed_warmup_or_canary_releases_newly_loaded_model():
    from tests.test_slow_orchestration import Backend
    from wmsched_llm.orchestration.slow import ResidencyCandidate
    backend = Backend(canary=False)
    slow = SlowOrchestrator(backend=backend)
    result = slow.execute_deployment(ResidencyCandidate({'new'}, .8, .9, 1., 100.), {'old'})
    assert not result['success']
    assert ('unload', 'new') in backend.calls


@pytest.mark.parametrize('memory', [6., -1., float('nan'), float('inf')])
def test_global_budget_is_checked_even_without_node_configuration(memory):
    from tests.test_slow_orchestration import Backend
    from wmsched_llm.orchestration.slow import ResidencyCandidate
    backend = Backend()
    slow = SlowOrchestrator(max_memory_mb=5., backend=backend)
    with pytest.raises(ValueError, match='memory budget'):
        slow.execute_deployment(ResidencyCandidate({'new'}, .8, .9, 1., memory), set())
    assert not backend.calls
