"""Real-inference outcome generation and versioned caching."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Protocol


class InferenceBackend(Protocol):
    model_id: str
    revision: str
    quantization: str

    def generate(self, prompt: str, max_new_tokens: int = 512, **decode: Any) -> Dict[str, Any]:
        ...


@dataclass
class InferenceCache:
    cache_dir: Path
    enabled: bool = True

    def __post_init__(self) -> None:
        if self.enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def cache_key(
        self,
        *,
        model_id: str,
        revision: str,
        quantization: str,
        prompt: str,
        decode_config: Mapping[str, Any],
        evaluator_version: str,
        max_new_tokens: int,
    ) -> str:
        payload = {
            "model_id": model_id,
            "revision": revision,
            "quantization": quantization,
            "prompt": prompt,
            "decode_config": dict(sorted(decode_config.items())),
            "evaluator_version": evaluator_version,
            "max_new_tokens": max_new_tokens,
        }
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            return None
        path = self.cache_dir / f"{key}.json"
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def put(self, key: str, result: Mapping[str, Any]) -> None:
        if self.enabled:
            path = self.cache_dir / f"{key}.json"
            path.write_text(json.dumps(dict(result), ensure_ascii=False), encoding="utf-8")


class GroundTruthGenerator:
    """Execute only explicitly registered real inference backends."""

    def __init__(
        self,
        backends: Mapping[str, InferenceBackend],
        cache_dir: Optional[Path] = None,
        enable_cache: bool = True,
        evaluator_version: str = "1.0",
    ) -> None:
        if not isinstance(backends, Mapping) or not backends:
            raise ValueError("GroundTruthGenerator requires registered inference backends")
        self.backends = dict(backends)
        self.model_pool = list(backends)
        self.evaluator_version = evaluator_version
        self.cache = InferenceCache(
            cache_dir or Path("artifacts/cache/inference"), enabled=enable_cache
        )

    def infer(
        self,
        model: str,
        prompt: str,
        max_new_tokens: int = 512,
        **decode_config: Any,
    ) -> Dict[str, Any]:
        if model not in self.backends:
            raise KeyError(f"Inference backend is not registered: {model}")
        backend = self.backends[model]
        key = self.cache.cache_key(
            model_id=backend.model_id,
            revision=backend.revision,
            quantization=backend.quantization,
            prompt=prompt,
            decode_config=decode_config,
            evaluator_version=self.evaluator_version,
            max_new_tokens=max_new_tokens,
        )
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        result = backend.generate(prompt, max_new_tokens=max_new_tokens, **decode_config)
        required = {"response", "input_tokens", "output_tokens", "inference_latency_ms"}
        missing = required.difference(result)
        if missing:
            raise ValueError(f"Inference backend omitted fields: {sorted(missing)}")
        record = {**result, "cache_key": key}
        self.cache.put(key, record)
        return record
