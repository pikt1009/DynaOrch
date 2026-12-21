import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def test_training_seed_override_does_not_change_partition_or_mutate_config():
    from wmsched_llm.multinode.dispatch_grpo_experiment import effective_config
    original = dict(seed=20261028, hidden_dim=64)
    changed = effective_config(original, 2027)
    assert changed == dict(original, training_seed=2027)
    assert original == dict(seed=20261028, hidden_dim=64)
    assert effective_config(original) == original
    for invalid in (True, -1, 2**32, 1.5):
        with pytest.raises(ValueError, match="training seed"):
            effective_config(original, invalid)


def fixture_context(tmp_path, monkeypatch):
    from tests.test_full_dispatch import case
    from wmsched_llm.multinode import dispatch_context
    from wmsched_llm.multinode.dispatch_binary import export_binary
    from wmsched_llm.multinode.full_dispatch import dispatch_actor
    from wmsched_llm.multinode.full_dispatch_train import checkpoint
    data, norm, predictor, scorer, cfg, binary, *_ = case()
    data["episodes"]["train"][0]["datasets"][-1] = "mbpp"
    config = dict(seed=7, hidden_dim=8, head_variant="raw", candidate=0,
        grpo_epochs=1, groups_per_epoch=1, group_size=2, update_epochs=1,
        grpo_learning_rate=.001, epsilon=.2)
    actor = dispatch_actor(data, config, "cpu")
    cuts = {"gsm8k": None, "mbpp": None}
    saved = checkpoint(actor, data, dict(normalizer=norm, predictor=predictor),
        scorer, cuts, binary, config, "calibrated_warmstart", 0)
    warm = tmp_path / "warmstart.pt"
    torch.save(saved, warm)
    export_binary(data, warm, tmp_path / "binary.pt", hidden_dim=8)
    check = copy.deepcopy(data)
    for ep in check["episodes"]["train"]:
        ep["request_ids"] = [value + "_check" for value in ep["request_ids"]]
    fit_keys = sorted({k for ep in data["episodes"]["train"] for k in zip(ep["datasets"], ep["request_ids"])})
    check_keys = sorted({k for ep in check["episodes"]["train"] for k in zip(ep["datasets"], ep["request_ids"])})
    bundle = dict(seed=7, binding="fixture", fit_keys=fit_keys, check_keys=check_keys)
    components = tmp_path / "components.pt"
    torch.save(dict(bundle_binding="fixture", fit_keys=fit_keys, normalizer=norm.state_dict(),
        head_state=scorer.head.state(), cutoffs=cuts, quality_baseline=data["quality_baseline"]), components)
    inputs = tmp_path / "inputs.pt"
    inputs.write_bytes(b"fixture")
    monkeypatch.setattr(dispatch_context, "load", lambda *args:
        (bundle, copy.deepcopy(data), copy.deepcopy(check), predictor, scorer.bank))
    args = SimpleNamespace(root=str(tmp_path), inputs=str(inputs), components=str(components),
        warmstart=str(warm), device="cpu")
    return args, config, saved


def test_frozen_check_runs_without_optimizers_and_does_not_change_checkpoint(tmp_path, monkeypatch):
    from wmsched_llm.multinode import dispatch_evaluate
    args, config, saved = fixture_context(tmp_path, monkeypatch)
    args.checkpoint = args.warmstart
    args.out_dir = str(tmp_path / "check")
    def forbidden(*a, **kw):
        raise AssertionError("Frozen evaluation must never optimize or fit")
    monkeypatch.setattr(torch.optim, "Adam", forbidden)
    from wmsched_llm.multinode.probe_risk import NumericRisk
    monkeypatch.setattr(NumericRisk, "fit", forbidden)
    report = dispatch_evaluate.run(args)
    assert not report["weights_updated"] and report["frozen_match"]
    assert not report["reserved_scored"] and not report["external_scored"]
    assert report["metrics"]["policy"]["occurrences"] > 0
    assert torch.load(args.checkpoint, weights_only=True)["binding"] == saved["binding"]
    assert Path(args.out_dir, "policy.parquet").is_file()


def test_training_override_is_saved_but_frozen_initialization_and_partition_stay_fixed(tmp_path, monkeypatch):
    from wmsched_llm.multinode import dispatch_grpo_experiment
    import yaml
    args, config, saved = fixture_context(tmp_path, monkeypatch)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    args.config = str(path)
    args.method = "exact"
    args.preflight_only = args.evaluate_only = False
    args.training_seed = 2027
    args.out_dir = str(tmp_path / "fit")
    report = dispatch_grpo_experiment.run(args)
    checkpoint = torch.load(Path(args.out_dir, "best.pt"), weights_only=True)
    assert checkpoint["config"]["seed"] == 7
    assert checkpoint["config"]["training_seed"] == 2027
    assert report["training_seed"] == 2027
    assert report["training"]["partition_seed"] == 7
    assert report["training"]["training_seed"] == 2027


def test_frozen_evaluation_rejects_checkpoint_from_other_fit_identities(tmp_path, monkeypatch):
    from wmsched_llm.multinode import dispatch_evaluate
    from wmsched_llm.multinode.full_dispatch_train import binding
    args, config, saved = fixture_context(tmp_path, monkeypatch)
    saved["training_keys"] = [("gsm8k", "other")]
    saved["binding"] = binding(saved)
    wrong = tmp_path / "other.pt"
    torch.save(saved, wrong)
    args.checkpoint, args.out_dir = str(wrong), str(tmp_path / "rejected")
    with pytest.raises(ValueError, match="training identities"):
        dispatch_evaluate.run(args)
