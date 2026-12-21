"""Hardware profiler for model instances."""

import time
import torch
import numpy as np
import psutil
from pathlib import Path
from typing import Callable, Dict, List, Optional
from datetime import datetime, timezone
import pandas as pd

try:
    import pynvml
    NVML_AVAILABLE = True
except ImportError:
    NVML_AVAILABLE = False

from ..schemas import (
    CapabilityLevel,
    LocationType,
    ModelInstanceSchema,
    ProfileSchema,
    QuantizationType,
)
from ..backends.transformers_backend import TransformersBackend


class HardwareProfiler:
    """Profiles model instances on target hardware."""

    def __init__(
        self,
        device: str = "cuda",
        warmup_runs: int = 3,
        measurement_runs: int = 10,
        backend_factory: Callable[[str, str], object] = TransformersBackend,
    ):
        self.device = device
        self.warmup_runs = warmup_runs
        self.measurement_runs = measurement_runs
        self.backend_factory = backend_factory

        if device == "cuda" and torch.cuda.is_available():
            self.device_name = torch.cuda.get_device_name(0)
            if NVML_AVAILABLE:
                pynvml.nvmlInit()
                self.nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            else:
                self.nvml_handle = None
        else:
            self.device_name = "CPU"
            self.nvml_handle = None

    def profile_instance(
        self,
        model_path: str,
        instance_key: str,
        test_prompts: List[str],
        max_new_tokens: int = 50
    ) -> ProfileSchema:
        """Profile a model instance with multiple test prompts."""

        print(f"[Profiler] Loading model: {model_path}")
        load_started = time.perf_counter()
        backend = self.backend_factory(model_path, self.device)
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        load_time_ms = (time.perf_counter() - load_started) * 1000

        # Warmup
        print(f"[Profiler] Warmup ({self.warmup_runs} runs)...")
        for prompt in test_prompts[:min(2, len(test_prompts))]:
            for _ in range(self.warmup_runs):
                backend.generate(prompt, max_new_tokens=max_new_tokens, temperature=0.0)

        # Measure
        print(f"[Profiler] Measuring ({self.measurement_runs} runs)...")
        latencies = []
        memory_measurements = []
        token_counts = []
        input_counts = []

        for run_idx in range(self.measurement_runs):
            for prompt in test_prompts:
                if self.device == "cuda" and torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                result = backend.generate(prompt, max_new_tokens=max_new_tokens, temperature=0.0)
                latency_ms = float(result["inference_latency_ms"])
                latencies.append(latency_ms)
                token_counts.append(result["output_tokens"])
                input_counts.append(result["input_tokens"])

                # Measure memory
                if self.device == "cuda" and torch.cuda.is_available():
                    memory_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
                    memory_measurements.append(memory_mb)
                else:
                    # CPU memory (approximate)
                    process = psutil.Process()
                    memory_mb = process.memory_info().rss / (1024 ** 2)
                    memory_measurements.append(memory_mb)

        # Compute statistics
        latencies = np.array(latencies)
        mean_latency = float(np.mean(latencies))
        p95_latency = float(np.percentile(latencies, 95))
        mean_memory = float(np.max(memory_measurements)) if memory_measurements else 0.0

        # Compute throughput (tokens/sec)
        total_tokens = sum(token_counts)
        total_time_sec = sum(latencies) / 1000
        throughput = total_tokens / total_time_sec if total_time_sec > 0 else 0.0

        profile = ProfileSchema(
            instance_key=instance_key,
            hardware=self.device_name.replace(" ", "_"),
            mean_latency_ms=mean_latency,
            p95_latency_ms=p95_latency,
            memory_mb=mean_memory,
            throughput_tokens_per_sec=throughput,
            energy_mj=None,
            energy_source="unavailable",
            load_time_ms=load_time_ms,
            switch_cost_ms=load_time_ms,
            prompt_tokens=max(1, int(round(float(np.mean(input_counts))))),
            output_tokens=max(1, int(round(float(np.mean(token_counts))))),
            batch_size=1,
            measured_at=datetime.now(timezone.utc),
            sample_count=len(latencies),
        )

        print(f"[Profiler] Results: mean={mean_latency:.1f}ms, p95={p95_latency:.1f}ms, mem={mean_memory:.1f}MB, throughput={throughput:.1f} tok/s")

        # Cleanup
        del backend
        if self.device == "cuda":
            torch.cuda.empty_cache()

        return profile

    def profile_model_pool(
        self,
        model_specs: List[Dict],
        test_prompts: List[str],
        output_path: Path
    ) -> pd.DataFrame:
        """Profile all models in the pool."""

        profiles = []

        for spec in model_specs:
            if spec.get("status") == "unavailable":
                continue
            if not spec.get("local_path") or not spec.get("instance_key"):
                raise ValueError("Profile candidate requires local_path and instance_key")
            profile = self.profile_instance(
                model_path=spec["local_path"],
                instance_key=spec["instance_key"],
                test_prompts=test_prompts,
                max_new_tokens=int(spec.get("max_new_tokens", 50)),
            )
            profiles.append(profile.model_dump(mode="json"))

        # Save to parquet
        df = pd.DataFrame(profiles)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output_path)

        print(f"[Profiler] Saved {len(profiles)} profiles to {output_path}")

        return df


def main():
    """Main profiling script."""
    import argparse
    import yaml

    parser = argparse.ArgumentParser(description="Profile model instances")
    parser.add_argument("--config", type=str, default="configs/profile_rtx5090.yaml")
    parser.add_argument("--out", type=str, default="artifacts/profiles/rtx5090.parquet")
    parser.add_argument("--device", type=str, default="cuda")

    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    lock_path = Path(config["model_lock"])
    if not lock_path.is_file():
        raise FileNotFoundError(lock_path)
    import json

    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    candidates = []
    for record in lock["candidates"]:
        if record.get("status") != "available":
            candidates.append(record)
            continue
        instance = ModelInstanceSchema(
            model_id=record["repo_id"],
            capability_level=CapabilityLevel(record["level"]),
            quantization=QuantizationType(record["quantization"]),
            location=LocationType(config["location"]),
            hardware_target=config["hardware_target"],
            revision=record["revision"],
            local_path=record["local_path"],
            artifact_hashes=record["artifact_hashes"],
        )
        candidates.append(
            {
                **record,
                "instance_key": instance.instance_key(),
                "max_new_tokens": config["max_new_tokens"],
            }
        )

    profiler = HardwareProfiler(
        device=args.device,
        warmup_runs=int(config["warmup_runs"]),
        measurement_runs=int(config["measurement_runs"]),
    )

    df = profiler.profile_model_pool(
        model_specs=candidates,
        test_prompts=config.get("test_prompts", []),
        output_path=Path(args.out)
    )

    print("\n[Summary]")
    print(df[["instance_key", "mean_latency_ms", "p95_latency_ms", "memory_mb", "throughput_tokens_per_sec"]])


if __name__ == "__main__":
    main()
