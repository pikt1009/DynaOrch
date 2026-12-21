import pandas as pd
import pytest

from wmsched_llm.difficulty.select_samples import select_candidate_ids


def _candidate_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "request_id": [f"request-{index:02d}" for index in range(20)],
            "predicted_index": [4, 3, 3, 2, 2, 2, 2, 2] + [1] * 6 + [0] * 6,
            "uncertainty": [index / 20 for index in range(20)],
        }
    )


def test_selector_is_deterministic_and_honors_sampling_mix():
    candidates = _candidate_frame()

    first = select_candidate_ids(
        candidates,
        count=10,
        high_fraction=0.5,
        uncertain_fraction=0.3,
        random_fraction=0.2,
        seed=2026,
    )
    second = select_candidate_ids(
        candidates,
        count=10,
        high_fraction=0.5,
        uncertain_fraction=0.3,
        random_fraction=0.2,
        seed=2026,
    )

    assert first["request_id"].tolist() == second["request_id"].tolist()
    assert len(first) == 10
    assert first["request_id"].is_unique
    assert first["selection_reason"].value_counts().to_dict() == {
        "predicted_high": 5,
        "uncertain": 3,
        "random": 2,
    }
    assert (first.loc[first["selection_reason"] == "predicted_high", "predicted_index"] >= 2).all()


def test_selector_fills_short_high_priority_pool_without_duplicates():
    candidates = _candidate_frame()
    candidates["predicted_index"] = 0
    candidates.loc[:1, "predicted_index"] = 3

    selected = select_candidate_ids(
        candidates,
        count=10,
        high_fraction=0.5,
        uncertain_fraction=0.3,
        random_fraction=0.2,
        seed=7,
    )

    assert len(selected) == 10
    assert selected["request_id"].is_unique
    assert (selected["selection_reason"] == "predicted_high").sum() == 2


def test_selector_rejects_invalid_sampling_fractions():
    with pytest.raises(ValueError, match="sum to 1"):
        select_candidate_ids(
            _candidate_frame(),
            count=10,
            high_fraction=0.5,
            uncertain_fraction=0.5,
            random_fraction=0.5,
            seed=2026,
        )
