import pandas as pd
import pytest

from wmsched_llm.difficulty.labels import build_difficulty_labels


REFERENCE_LEVELS = {
    ("org/model-0", "bf16"): 0,
    ("org/model-1", "bf16"): 1,
    ("org/model-2", "bf16"): 2,
    ("org/model-3", "bf16"): 3,
}


def _rows(request_id: str, scores: list[float]) -> list[dict]:
    rows = []
    for level, score in enumerate(scores):
        rows.append(
            {
                "request_id": request_id,
                "dataset": "fixture",
                "split": "validation",
                "instance_key": f"reference-{level}",
                "model_id": f"org/model-{level}",
                "quantization": "bf16",
                "task_score": score,
            }
        )
        rows.append(
            {
                "request_id": request_id,
                "dataset": "fixture",
                "split": "validation",
                "instance_key": f"efficient-{level}",
                "model_id": f"org/model-{level}-quantized",
                "quantization": "awq",
                "task_score": score,
            }
        )
    return rows


def test_labels_use_first_passing_reference_level_and_preserve_non_monotonicity():
    frame = pd.DataFrame(
        _rows("easy", [1.0, 1.0, 1.0, 1.0])
        + _rows("non_monotonic", [0.0, 1.0, 1.0, 0.0])
        + _rows("unresolved", [0.0, 0.0, 0.0, 0.0])
    )

    labels = build_difficulty_labels(frame, REFERENCE_LEVELS, pass_threshold=1.0)
    indexed = labels.set_index("request_id")

    assert indexed.loc["easy", "true_level"] == 0
    assert indexed.loc["easy", "label"] == "level_0"
    assert indexed.loc["non_monotonic", "true_level"] == 1
    assert indexed.loc["non_monotonic", "monotonic_violation"]
    assert indexed.loc["unresolved", "true_level"] == -1
    assert indexed.loc["unresolved", "label"] == "bot"
    assert indexed.loc["unresolved", "is_bot"]


def test_missing_reference_level_is_rejected():
    frame = pd.DataFrame(_rows("incomplete", [0.0, 1.0, 1.0, 1.0]))
    frame = frame[frame["model_id"] != "org/model-2"]

    with pytest.raises(ValueError, match="missing reference levels"):
        build_difficulty_labels(frame, REFERENCE_LEVELS, pass_threshold=1.0)


def test_duplicate_reference_outcome_is_rejected():
    frame = pd.DataFrame(_rows("duplicate", [0.0, 1.0, 1.0, 1.0]))
    duplicate = frame[
        (frame["model_id"] == "org/model-1") & (frame["quantization"] == "bf16")
    ]

    with pytest.raises(ValueError, match="duplicate reference outcomes"):
        build_difficulty_labels(
            pd.concat([frame, duplicate], ignore_index=True),
            REFERENCE_LEVELS,
            pass_threshold=1.0,
        )


def test_invalid_or_missing_scores_are_rejected():
    frame = pd.DataFrame(_rows("bad-score", [0.0, 1.0, 1.0, 1.0]))
    frame.loc[frame["model_id"] == "org/model-3", "task_score"] = float("nan")

    with pytest.raises(ValueError, match="finite task_score"):
        build_difficulty_labels(frame, REFERENCE_LEVELS, pass_threshold=1.0)

