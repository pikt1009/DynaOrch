import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from wmsched_llm.difficulty import estimator as module
from wmsched_llm.difficulty import train
from wmsched_llm.schemas import TaskType


class Embedder:
    def __init__(self, *args, **kwargs):
        pass

    def get_sentence_embedding_dimension(self):
        return 8

    def to(self, device):
        return self

    def encode(self, texts, convert_to_tensor=False, **kwargs):
        single = isinstance(texts, str)
        texts = [texts] if single else texts
        values = np.asarray([
            [1.0, len(text) / 100, *[text.count(str(i)) / 10 for i in range(6)]]
            for text in texts
        ], dtype=np.float32)
        values /= np.linalg.norm(values, axis=1, keepdims=True)
        if single:
            values = values[0]
        return torch.from_numpy(values) if convert_to_tensor else values


def new_model():
    cls = getattr(module, "HierarchicalDifficultyClassifier", None)
    assert cls is not None, "need independent bot and categorical capability heads"
    return cls(embedding_dim=8, hidden_dims=[512, 128], dropout=0.0)


def test_probabilities_are_normalized_without_ordering_bot_as_level_four():
    convert = getattr(module, "hierarchical_logits_to_class_probabilities", None)
    assert callable(convert), "need hierarchical five-class probabilities"
    logits = torch.tensor([[0., 1., 2., 3., -2.], [3., 2., 1., 0., 2.]])
    probabilities = convert(logits)
    assert torch.allclose(probabilities.sum(1), torch.ones(2))
    assert torch.allclose(probabilities[:, 4], logits[:, 4].sigmoid())
    assert torch.allclose(
        probabilities[:, :4] / (1 - probabilities[:, 4:]),
        logits[:, :4].softmax(1),
    )
    assert np.allclose(train._class_probabilities(logits.numpy(), 1., "hierarchical"),
                       probabilities.numpy())


def test_task_conditioned_heads_allow_identical_inputs_to_have_different_levels():
    model = new_model()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.level_heads[0].bias[0] = 8.
        model.level_heads[1].bias[2] = 8.
        for head in model.bot_heads:
            head.bias.fill_(-8.)
    logits = model(torch.ones(2, 8), torch.tensor([[0.], [1.]]),
                   torch.zeros(2, 1), torch.zeros(2, 1))
    assert module.hierarchical_logits_to_class_probabilities(logits).argmax(1).tolist() == [0, 2]
    for invalid in (2., -1., .5, float("nan")):
        with pytest.raises(ValueError, match="task"):
            model(torch.ones(1, 8), torch.tensor([[invalid]]),
                  torch.zeros(1, 1), torch.zeros(1, 1))


def test_bot_samples_do_not_train_capability_head_and_all_bot_batch_is_finite():
    loss_fn = getattr(train, "hierarchical_training_loss", None)
    assert callable(loss_fn), "bot supervision must not invent a capability level"
    logits = torch.zeros(3, 5, requires_grad=True)
    loss = loss_fn(logits, torch.full((3,), 4), torch.ones(4), torch.ones(2),
                   label_smoothing=0.)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.equal(logits.grad[:, :4], torch.zeros(3, 4))
    assert (logits.grad[:, 4] < 0).all()


def test_ordinary_examples_train_both_heads_with_task_specific_weights():
    loss_fn = getattr(train, "hierarchical_training_loss", None)
    assert callable(loss_fn)
    logits = torch.zeros(2, 5, requires_grad=True)
    loss = loss_fn(logits, torch.tensor([1, 3]), torch.ones(2, 4),
                   torch.ones(2, 2), task_codes=torch.tensor([0, 1]), label_smoothing=0.)
    loss.backward()
    assert torch.isfinite(loss)
    assert (logits.grad[:, 4] > 0).all()
    assert logits.grad[0, 1] < 0 and logits.grad[1, 3] < 0


def test_new_metrics_separate_bot_misses_from_ordinary_underestimation():
    logits = np.asarray([[9., 0., 0., 0., -9.], [9., 0., 0., 0., -9.],
                         [0., 0., 0., 0., 9.]])
    metrics, _, _ = train._classification_metrics(
        logits, np.asarray([3, 4, 0]), 1., "hierarchical",
    )
    assert metrics["ordinary_severe_underestimation_rate"] == .5
    assert metrics["ordinary_as_bot_rate"] == .5
    assert metrics["bot_miss_rate"] == 1.
    assert metrics["metric_schema"] == "bot_separate_v1"


def test_new_checkpoint_runtime_matches_batch_probability_conversion(tmp_path):
    model = new_model().eval()
    path = tmp_path / "best.pt"
    torch.save({"model": model.state_dict(), "classifier_type": "hierarchical",
                "embedding_dim": 8, "label_names": list(train.LABEL_NAMES),
                "temperature": 1.5, "output_token_priors": {"gsm8k": 73, "mbpp": 66}}, path)
    estimator = module.DifficultyEstimator(embedding_model=Embedder(),
                                          classifier_checkpoint=path, device="cpu")
    for task, code, prior in ((TaskType.MATH, 0, 73), (TaskType.CODE, 1, 66)):
        actual = estimator._stage1_details("question", task, 20, 999)
        logits = model(torch.tensor(Embedder().encode("question")).unsqueeze(0),
                       torch.tensor([[code]]), torch.tensor([[20 / 2048]]),
                       torch.tensor([[prior / 2048]]))
        expected = module.hierarchical_logits_to_class_probabilities(logits / 1.5)
        assert torch.allclose(actual["probability_tensor"], expected, atol=1e-6)
        assert actual["predicted_index"] == expected.argmax(1).item()


@pytest.fixture
def training_case(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers",
                        SimpleNamespace(SentenceTransformer=Embedder))
    config = yaml.safe_load((Path(__file__).parents[1]
                             / "configs/difficulty.yaml").read_text(encoding="utf-8"))
    local_embedding = tmp_path / "embedding"
    local_embedding.mkdir()
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({"support_models": {"embedding": {
        "model_id": config["embedding_model"], "revision": "frozen-test-revision",
        "local_path": str(local_embedding),
    }}}), encoding="utf-8")
    config.update(classifier_type="hierarchical", class_weighting="sqrt_inverse_frequency",
                  model_lock=str(lock), epochs=2, early_stopping_patience=2,
                  calibrate_decision_thresholds=False, underestimation_penalty=0.)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    paths = {}
    for split in ("train", "validation", "test"):
        labels, outcomes = [], []
        for dataset in ("gsm8k", "mbpp"):
            samples = []
            for i, label in enumerate(train.LABEL_NAMES):
                key = f"{dataset}_{split}_{i}"
                sample = {"id": key, "question": f"{split} math problem {i}",
                          "text": f"{split} code problem {i}",
                          "test_list": [f"assert answer() == {i}"], "test_setup_code": ""}
                samples.append(sample)
                labels.append(dict(dataset=dataset, split=split, request_id=key, label=label))
                outcomes.append(dict(dataset=dataset, split=split, request_id=key,
                                     input_tokens=20 + i, output_tokens=40 + i))
            directory = tmp_path / "processed" / dataset
            directory.mkdir(parents=True, exist_ok=True)
            (directory / f"{split}.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in samples), encoding="utf-8")
        label_path = tmp_path / f"{split}_labels.parquet"
        outcome_path = tmp_path / f"{split}_outcomes.parquet"
        pd.DataFrame(labels).to_parquet(label_path)
        pd.DataFrame(outcomes).to_parquet(outcome_path)
        paths[split] = (label_path, outcome_path)
    argv = ["--config", str(config_path), "--train-labels", str(paths["train"][0]),
            "--val-labels", str(paths["validation"][0]), "--train-outcomes", str(paths["train"][1]),
            "--val-outcomes", str(paths["validation"][1]), "--data-root", str(tmp_path / "processed"),
            "--device", "cpu", "--out-dir", str(tmp_path / "training")]
    return tmp_path, paths, argv


def test_real_training_pipeline_saves_loadable_model_and_per_dataset_metrics(training_case):
    root, _, argv = training_case
    output = train.run_training(train.build_parser().parse_args(argv))
    state = torch.load(output / "best.pt", weights_only=False)
    assert state["classifier_type"] == "hierarchical"
    report = json.loads((output / "metrics.json").read_text())
    assert report["metric_schema"] == "bot_separate_v1"
    assert set(report["per_dataset"]) == {"gsm8k", "mbpp"}
    assert report["threshold_constraint_satisfied"] is None
    estimator = module.DifficultyEstimator(embedding_model=Embedder(),
                                          classifier_checkpoint=output / "best.pt", device="cpu")
    records = pd.read_parquet(output / "predictions.parquet")
    for record in records.to_dict("records"):
        dataset = record["dataset"]
        sample_path = root / "processed" / dataset / "validation.jsonl"
        sample = next(json.loads(line) for line in sample_path.read_text().splitlines()
                      if json.loads(line)["id"] == record["request_id"])
        from wmsched_llm.evaluation.generate_outcomes import build_task_prompt
        result = estimator._stage1_details(build_task_prompt(dataset, sample),
                                          TaskType.MATH if dataset == "gsm8k" else TaskType.CODE,
                                          20 + train.LABEL_NAMES.index(record["label"]), 999)
        assert result["predicted_index"] == record["predicted_index"]
        for name, probability in result["probabilities"].items():
            assert probability == pytest.approx(record[f"prob_{name}"], abs=1e-6)


def test_training_rejects_test_labels_before_encoding(training_case):
    _, paths, argv = training_case
    argv[argv.index("--val-labels") + 1] = str(paths["test"][0])
    argv[argv.index("--val-outcomes") + 1] = str(paths["test"][1])
    with pytest.raises(ValueError, match="validation"):
        train.run_training(train.build_parser().parse_args(argv))


def test_frozen_evaluation_never_fits_or_updates_and_preserves_checkpoint(training_case, monkeypatch):
    root, paths, argv = training_case
    output = train.run_training(train.build_parser().parse_args(argv))
    checkpoint = output / "best.pt"
    before = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    def forbidden(*args, **kwargs):
        pytest.fail("frozen evaluation must not train or calibrate")
    monkeypatch.setattr(train, "fit_temperature", forbidden)
    monkeypatch.setattr(torch.optim, "AdamW", forbidden)
    args = train.build_parser().parse_args([
        "--evaluate-only", "--checkpoint", str(checkpoint),
        "--eval-labels", str(paths["test"][0]), "--eval-outcomes", str(paths["test"][1]),
        "--model-lock", str(root / "lock.json"), "--data-root", str(root / "processed"),
        "--device", "cpu", "--out-dir", str(root / "evaluation"),
    ])
    result = train.run_evaluation(args)
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == before
    assert not (result / "best.pt").exists()
    metrics = json.loads((result / "metrics.json").read_text())
    assert metrics["mode"] == "frozen_evaluation"
    assert metrics["samples"] == 10
    assert set(metrics["per_dataset"]) == {"gsm8k", "mbpp"}
    with pytest.raises(FileExistsError):
        train.run_evaluation(args)


def test_probe_feature_pipeline_uses_hierarchical_probabilities(training_case):
    from wmsched_llm.difficulty import probe_train
    root, paths, argv = training_case
    output = train.run_training(train.build_parser().parse_args(argv))
    estimator = module.DifficultyEstimator(embedding_model=Embedder(),
                                          classifier_checkpoint=output / "best.pt", device="cpu")
    labels_path, outcomes_path = paths["validation"]
    labels = pd.read_parquet(labels_path)
    probes = labels[train.RECORD_KEY].copy()
    probes["protocol_hash"] = "fixed-protocol"
    probes["probe_prefix"] = "partial answer"
    probes["output_tokens"] = 10
    probes["mean_normalized_entropy"] = .3
    probes["mean_confidence"] = .7
    probes_path = root / "validation_probes.parquet"
    probes.to_parquet(probes_path)
    _, targets, probabilities, predictions, _ = probe_train._materialize_features(
        labels_path, probes_path, root / "processed", estimator,
        estimator.output_token_priors, 20, [str(outcomes_path)],
    )
    saved = pd.read_parquet(output / "predictions.parquet")
    assert torch.allclose(probabilities, torch.tensor(
        saved[[f"prob_{name}" for name in train.LABEL_NAMES]].to_numpy(), dtype=torch.float32,
    ), atol=1e-6)
    assert predictions.tolist() == saved["predicted_index"].tolist()
    audit = probe_train._audit_stage1(targets, predictions, output / "metrics.json")
    assert audit["baseline_matches_reference"] is True


def test_prior_repaired_checkpoint_matches_runtime_probe_and_frozen_evaluation(training_case, monkeypatch):
    from wmsched_llm.difficulty import recalibrate, probe_train
    from wmsched_llm.evaluation.generate_outcomes import build_task_prompt
    root, paths, argv = training_case
    original = train.run_training(train.build_parser().parse_args(argv))
    output = recalibrate.run_recalibration(SimpleNamespace(
        run_dir=str(original), out_dir=str(root / "prior_fixed"), correct_bot_prior=True))
    checkpoint = output / "best.pt"
    estimator = module.DifficultyEstimator(embedding_model=Embedder(),
                                          classifier_checkpoint=checkpoint, device="cpu")
    def forbidden(*args, **kwargs):
        pytest.fail("frozen evaluation must not train or calibrate")
    monkeypatch.setattr(train, "fit_temperature", forbidden)
    monkeypatch.setattr(torch.optim, "AdamW", forbidden)
    args = train.build_parser().parse_args([
        "--evaluate-only", "--checkpoint", str(checkpoint),
        "--eval-labels", str(paths["test"][0]), "--eval-outcomes", str(paths["test"][1]),
        "--model-lock", str(root / "lock.json"), "--data-root", str(root / "processed"),
        "--device", "cpu", "--out-dir", str(root / "prior_test"),
    ])
    evaluation = train.run_evaluation(args)
    for run_dir, split in ((output, "validation"), (evaluation, "test")):
        for record in pd.read_parquet(run_dir / "predictions.parquet").to_dict("records"):
            dataset = record["dataset"]
            sample_path = root / "processed" / dataset / f"{split}.jsonl"
            sample = next(json.loads(line) for line in sample_path.read_text().splitlines()
                          if json.loads(line)["id"] == record["request_id"])
            result = estimator._stage1_details(
                build_task_prompt(dataset, sample),
                TaskType.MATH if dataset == "gsm8k" else TaskType.CODE,
                20 + train.LABEL_NAMES.index(record["label"]), 999)
            assert result["predicted_index"] == record["predicted_index"]
            for name, probability in result["probabilities"].items():
                assert probability == pytest.approx(record[f"prob_{name}"], abs=1e-6)
    labels_path, outcomes_path = paths["validation"]
    probes = pd.read_parquet(labels_path)[train.RECORD_KEY].copy()
    probes["protocol_hash"] = "fixed-protocol"
    probes["probe_prefix"] = "partial answer"
    probes["output_tokens"] = 10
    probes["mean_normalized_entropy"] = .3
    probes["mean_confidence"] = .7
    probes_path = root / "prior_probes.parquet"
    probes.to_parquet(probes_path)
    _, _, probabilities, predictions, _ = probe_train._materialize_features(
        labels_path, probes_path, root / "processed", estimator,
        estimator.output_token_priors, 20, [str(outcomes_path)])
    saved = pd.read_parquet(output / "predictions.parquet")
    assert np.allclose(probabilities.numpy(), saved[[f"prob_{name}" for name in train.LABEL_NAMES]], atol=1e-6)
    assert predictions.tolist() == saved["predicted_index"].tolist()


def test_per_task_weights_are_not_changed_by_other_task_distribution():
    weight_fn = getattr(train, "hierarchical_class_weights", None)
    assert callable(weight_fn)
    code_labels = np.asarray([0, 0, 1, 2, 3, 4])
    first = weight_fn(np.concatenate([np.arange(5), code_labels]),
                      np.concatenate([np.zeros(5), np.ones(6)]), "sqrt_inverse_frequency")
    second = weight_fn(np.concatenate([np.tile(np.arange(5), 10), code_labels]),
                       np.concatenate([np.zeros(50), np.ones(6)]), "sqrt_inverse_frequency")
    assert np.allclose(first[0][1], second[0][1])
    assert np.allclose(first[1][1], second[1][1])


def test_bot_only_metrics_do_not_report_fake_ordinary_safety():
    metrics, _, _ = train._classification_metrics(
        np.asarray([[9., 0., 0., 0., -9.]]), np.asarray([4]), 1., "hierarchical",
    )
    assert metrics["ordinary_severe_underestimation_rate"] is None
    assert metrics["ordinary_as_bot_rate"] is None
    assert metrics["bot_miss_rate"] == 1.


@pytest.mark.parametrize('correct_prior', [False, True])
def test_existing_candidate_scorer_does_not_softmax_new_raw_heads(training_case, monkeypatch, correct_prior):
    from wmsched_llm.difficulty import select_samples
    root, paths, argv = training_case
    output = train.run_training(train.build_parser().parse_args(argv))
    if correct_prior:
        from wmsched_llm.difficulty import recalibrate
        output = recalibrate.run_recalibration(SimpleNamespace(
            run_dir=str(output), out_dir=str(root / 'scorer_prior_fixed'), correct_bot_prior=True))
    monkeypatch.setattr(select_samples, "_token_counts", lambda prompts, lock: [20 + i for i in range(5)])
    args = SimpleNamespace(checkpoint=str(output / "best.pt"), dataset="mbpp", split="validation",
                           data_root=str(root / "processed"), exclude_labels=[], count=5,
                           model_lock=str(root / "lock.json"), device="cpu", batch_size=32)
    scored, _ = select_samples.score_candidates(args)
    saved = pd.read_parquet(output / "predictions.parquet")
    saved = saved[saved["dataset"] == "mbpp"]
    assert np.allclose(scored[[f"prob_{name}" for name in train.LABEL_NAMES]],
                       saved[[f"prob_{name}" for name in train.LABEL_NAMES]], atol=1e-6)


def test_bot_only_validation_can_save_checkpoint_without_fake_safety(training_case):
    _, paths, argv = training_case
    labels_path = paths["validation"][0]
    labels = pd.read_parquet(labels_path)
    labels["label"] = "bot"
    labels.to_parquet(labels_path)
    output = train.run_training(train.build_parser().parse_args(argv))
    report = json.loads((output / "metrics.json").read_text())
    assert (output / "best.pt").is_file()
    assert report["calibrated"]["ordinary_severe_underestimation_rate"] is None
    assert report["ordinary_severe_cap_satisfied"] is None
