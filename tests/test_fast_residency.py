from wmsched_llm.orchestration.fast import FastOrchestrator
from wmsched_llm.orchestration.reservations import ReservationManager
from wmsched_llm.schemas import LocationType
from tests.test_fast_orchestration import Difficulty, RecordingDifficulty, Guard, Planner, instances, request, router


def build(difficulty=None, pool=None):
    return FastOrchestrator(difficulty or Difficulty(), router(),
        Planner({0: {'utility': .2}, 1: {'utility': .9}}), Guard(), pool or instances(),
        ReservationManager({'a': 1, 'b': 1, 'c': 1}), probe_backend=object(),
        probe_instance_key='a', probe_latency_budget_ms=5.)


def test_forward_to_resident_on_another_node_is_not_model_reload():
    pool = instances()
    pool['a'].update(node_id='left', resident=True)
    pool['b'].update(node_id='right', resident=True, switch_cost_ms=10000.)
    orch = build(pool=pool)
    assert orch._utility('b', {'utility': .9}, 'a') == .9


def test_nonresident_and_draining_instances_are_masked():
    pool = instances()
    pool['a']['resident'] = False
    pool['b']['draining'] = True
    orch = build(pool=pool)
    from wmsched_llm.schemas import SafetyAttributes
    attrs = SafetyAttributes(content_risk=0., privacy_scope=LocationType.CLOUD, requires_sandbox=False)
    assert not orch.create_action_mask(request(), attrs, pool).allowed_instances


def test_private_request_cannot_probe_cloud_instance():
    pool, difficulty = instances(), RecordingDifficulty()
    pool['a']['location'] = LocationType.CLOUD
    pool['b']['location'] = LocationType.PRIVATE
    orch = build(difficulty, pool)
    req = request()
    req.privacy_scope = LocationType.PRIVATE
    orch.route_request(req, {'probe_budget_ms': 10.})
    assert difficulty.kwargs['has_small_model_resident'] is False


def test_probe_cannot_use_busy_reservation_and_is_released_after_call():
    difficulty = RecordingDifficulty()
    orch = build(difficulty)
    orch.reservations.acquire('a')
    orch.route_request(request(), {'probe_budget_ms': 10.})
    assert difficulty.kwargs['has_small_model_resident'] is False
    orch.reservations.release('a')
    orch.route_request(request(), {'probe_budget_ms': 10.})
    assert difficulty.kwargs['has_small_model_resident'] is True
    assert orch.reservations.in_use('a') == 0
