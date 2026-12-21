from wmsched_llm.orchestration.slow import ResidencyCandidate, SlowOrchestrator


class Backend:
    def __init__(self, canary=True):
        self.canary = canary
        self.calls = []

    def verify(self, key): self.calls.append(("verify", key)); return True
    def load(self, key): self.calls.append(("load", key)); return True
    def warmup(self, key): self.calls.append(("warmup", key)); return True
    def health(self, key): self.calls.append(("health", key)); return True
    def canary_test(self, key): self.calls.append(("canary", key)); return self.canary
    def drain(self, key): self.calls.append(("drain", key))
    def unload(self, key): self.calls.append(("unload", key))


def test_trigger_requires_sustained_drift_and_cooldown():
    clock = [1000.0]
    slow = SlowOrchestrator(cooldown_sec=100, clock=lambda: clock[0])
    assert not slow.should_trigger([{"drift": True}, {"drift": False}, {"drift": True}])
    assert slow.should_trigger([{"drift": True}] * 3)
    slow.last_adjustment_time = 950.0
    assert not slow.should_trigger([{"drift": True}] * 3)


def test_failed_canary_preserves_old_resident_set():
    backend = Backend(canary=False)
    slow = SlowOrchestrator(backend=backend, clock=lambda: 1000.0)
    current = {"old"}
    target = ResidencyCandidate({"new"}, 0.8, 0.9, 2.0, 100.0)
    result = slow.execute_deployment(target, current)
    assert result["success"] is False
    assert result["new_resident_set"] == ["old"]
    assert current == {"old"}
