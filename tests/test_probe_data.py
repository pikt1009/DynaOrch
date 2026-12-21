from pathlib import Path

import pandas as pd
import pytest

from wmsched_llm.difficulty.probe_data import (
    ProbeProtocol,
    generate_probe_rows,
    validate_probe_frame,
)


def _protocol(tokens=20):
    return ProbeProtocol(
        model_id="Qwen/Qwen3-0.6B",
        revision="abc123",
        max_new_tokens=tokens,
        temperature=0.0,
    )


def _valid_row(protocol):
    return {
        "dataset": "gsm8k",
        "split": "train",
        "request_id": "gsm8k_train_0",
        "probe_prefix": "partial answer",
        "input_tokens": 10,
        "output_tokens": 2,
        "probe_latency_ms": 3.0,
        "mean_normalized_entropy": 0.5,
        "mean_confidence": 0.7,
        "probe_model_id": protocol.model_id,
        "probe_revision": protocol.revision,
        "protocol_hash": protocol.protocol_hash(),
        "cache_key": "cache",
    }


def test_protocol_hash_is_deterministic_and_sensitive_to_token_budget():
    assert _protocol().protocol_hash() == _protocol().protocol_hash()
    assert _protocol().protocol_hash() != _protocol(tokens=10).protocol_hash()


def test_probe_frame_rejects_duplicates_nonfinite_and_protocol_mismatch():
    protocol = _protocol()
    row = _valid_row(protocol)
    with pytest.raises(ValueError, match="duplicate"):
        validate_probe_frame(pd.DataFrame([row, row]), protocol)

    bad = dict(row, mean_confidence=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        validate_probe_frame(pd.DataFrame([bad]), protocol)

    with pytest.raises(ValueError, match="protocol"):
        validate_probe_frame(pd.DataFrame([row]), _protocol(tokens=10))


class _ProbeBackend:
    def __init__(self):
        self.calls = 0

    def probe(self, prompt, max_new_tokens=20):
        self.calls += 1
        return {
            "response": "prefix",
            "input_tokens": 11,
            "output_tokens": 1,
            "inference_latency_ms": 4.0,
            "mean_normalized_entropy": 0.4,
            "mean_confidence": 0.8,
        }


def test_generation_skips_existing_request_and_preserves_protocol(tmp_path: Path):
    data = tmp_path / "gsm8k" / "train.jsonl"
    data.parent.mkdir(parents=True)
    data.write_text(
        '{"id":"gsm8k_train_0","question":"1+1?","answer":"#### 2"}\n'
        '{"id":"gsm8k_train_1","question":"2+2?","answer":"#### 4"}\n',
        encoding="utf-8",
    )
    labels = pd.DataFrame(
        [
            {"dataset": "gsm8k", "split": "train", "request_id": "gsm8k_train_0"},
            {"dataset": "gsm8k", "split": "train", "request_id": "gsm8k_train_1"},
        ]
    )
    protocol = _protocol()
    backend = _ProbeBackend()

    rows = generate_probe_rows(
        labels=labels,
        data_root=tmp_path,
        protocol=protocol,
        backend=backend,
        existing_keys={("gsm8k", "train", "gsm8k_train_0", protocol.protocol_hash())},
    )

    assert backend.calls == 1
    assert len(rows) == 1
    assert rows[0]["request_id"] == "gsm8k_train_1"
    assert rows[0]["protocol_hash"] == protocol.protocol_hash()
    validate_probe_frame(pd.DataFrame(rows), protocol)
