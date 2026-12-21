from wmsched_llm.evaluation.runner import RequestEvent
from wmsched_llm.evaluation.simulator import DiscreteEventSimulator


def events():
    return [
        RequestEvent("r1", 0.0, "a", "math", 1000, 1),
        RequestEvent("r2", 0.01, "b", "math", 1000, 1),
        RequestEvent("r3", 0.02, "c", "math", 1000, 1),
    ]


def test_burst_builds_queue_without_wall_clock_sleep():
    simulator = DiscreteEventSimulator(
        {"m": {"mean_latency_ms": 100.0, "switch_cost_ms": 0.0}}, mode="profile_driven"
    )
    outcomes = simulator.run(events(), lambda event: "m", lambda event, model: 1.0)
    assert [item["request_id"] for item in outcomes] == ["r1", "r2", "r3"]
    assert outcomes[0]["queue_latency_ms"] == 0
    assert outcomes[1]["queue_latency_ms"] == 90
    assert outcomes[2]["queue_latency_ms"] == 180


def test_switch_cost_is_included_in_total_latency():
    profiles = {
        "a": {"mean_latency_ms": 10.0, "switch_cost_ms": 0.0},
        "b": {"mean_latency_ms": 10.0, "switch_cost_ms": 7.0},
    }
    simulator = DiscreteEventSimulator(profiles, mode="profile_driven")
    outcome = simulator.run(
        events()[:2], lambda event: "a" if event.request_id == "r1" else "b",
        lambda event, model: 1.0,
    )[1]
    assert outcome["switch_latency_ms"] == 7.0
    assert outcome["total_latency_ms"] >= 17.0


def test_replay_is_deterministic():
    simulator = DiscreteEventSimulator(
        {"m": {"mean_latency_ms": 20.0, "switch_cost_ms": 0.0}}, mode="profile_driven"
    )
    first = simulator.run(events(), lambda event: "m", lambda event, model: 0.5)
    second = simulator.run(events(), lambda event: "m", lambda event, model: 0.5)
    assert first == second
