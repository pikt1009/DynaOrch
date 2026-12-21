from wmsched_llm.profiling.run import HardwareProfiler


class FakeBackend:
    def generate(self, prompt, max_new_tokens=8, temperature=0.0):
        return {
            "response": "ok",
            "input_tokens": 3,
            "output_tokens": 2,
            "inference_latency_ms": 1.0,
        }


def test_profiler_emits_canonical_profile_without_fabricated_energy():
    profiler = HardwareProfiler(
        device="cpu",
        warmup_runs=0,
        measurement_runs=2,
        backend_factory=lambda path, device: FakeBackend(),
    )
    profile = profiler.profile_instance("fixture", "candidate-key", ["hello"], 8)
    assert profile.instance_key == "candidate-key"
    assert profile.prompt_tokens == 3
    assert profile.output_tokens == 2
    assert profile.energy_source == "unavailable"
    assert profile.energy_mj is None
    assert profile.load_time_ms >= 0
