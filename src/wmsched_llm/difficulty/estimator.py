"""Two-stage difficulty estimator."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import hashlib
import json
import math
from typing import Any, Dict, List, Optional, Tuple
from pathlib import Path
import json

from ..schemas import CapabilityLevel, TaskType
from .probe_model import (
    FEATURE_SCHEMA,
    ProbeOrdinalDifficultyClassifier,
    ProbeCategoricalDifficultyClassifier,
    build_probe_features,
    ordinal_logits_to_class_probabilities as probe_ordinal_probabilities,
)


LABEL_NAMES = ["level_0", "level_1", "level_2", "level_3", "bot"]
MULTILABEL_SCHEMA = "difficulty5_success4_v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class DifficultyClassifierStage1(nn.Module):
    """Stage 1: Embedding + MLP classifier."""

    def __init__(
        self,
        embedding_dim: int = 384,
        hidden_dims: List[int] = [512, 128],
        num_classes: int = 5,  # 4 levels + 1 bot
        dropout: float = 0.1
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes

        # Build MLP
        layers = []
        input_dim = embedding_dim + 3  # + task_type(1) + input_len(1) + output_len(1)

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            input_dim = hidden_dim

        layers.append(nn.Linear(input_dim, num_classes))
        self.mlp = nn.Sequential(*layers)

    def forward(self, embedding: torch.Tensor, task_type: torch.Tensor,
                input_len: torch.Tensor, output_len: torch.Tensor) -> torch.Tensor:
        """
        Args:
            embedding: (batch, embedding_dim)
            task_type: (batch, 1) - encoded as 0/1/2 for math/code/safety
            input_len: (batch, 1) - normalized
            output_len: (batch, 1) - normalized

        Returns:
            logits: (batch, num_classes)
        """
        features = torch.cat([embedding, task_type, input_len, output_len], dim=1)
        logits = self.mlp(features)
        return logits


class OrdinalDifficultyClassifier(nn.Module):
    """Cumulative-link head for the ordered levels 0, 1, 2, 3 and bot."""

    def __init__(
        self,
        embedding_dim: int = 384,
        hidden_dims: List[int] = [512, 128],
        num_thresholds: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        if num_thresholds != 4:
            raise ValueError("WMSched ordinal difficulty requires four thresholds")
        layers = []
        input_dim = embedding_dim + 3
        for hidden_dim in hidden_dims:
            layers.extend(
                [nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
            )
            input_dim = hidden_dim
        self.features = nn.Sequential(*layers)
        self.score = nn.Linear(input_dim, 1, bias=False)
        self.threshold_start = nn.Parameter(torch.tensor(-1.5))
        initial_delta = math.log(math.expm1(1.0))
        self.threshold_deltas = nn.Parameter(
            torch.full((num_thresholds - 1,), initial_delta)
        )

    def ordered_thresholds(self) -> torch.Tensor:
        positive_deltas = F.softplus(self.threshold_deltas)
        return torch.cat(
            [
                self.threshold_start.reshape(1),
                self.threshold_start + torch.cumsum(positive_deltas, dim=0),
            ]
        )

    def forward(
        self,
        embedding: torch.Tensor,
        task_type: torch.Tensor,
        input_len: torch.Tensor,
        output_len: torch.Tensor,
    ) -> torch.Tensor:
        features = torch.cat([embedding, task_type, input_len, output_len], dim=1)
        score = self.score(self.features(features))
        return score - self.ordered_thresholds().unsqueeze(0)


class HierarchicalDifficultyClassifier(nn.Module):
    """Task-conditioned bot gate and unordered four-level capability heads."""

    def __init__(self, embedding_dim: int = 384,
                 hidden_dims: Optional[List[int]] = None, dropout: float = 0.1):
        super().__init__()
        self.embedding_dim = embedding_dim
        layers = []
        input_dim = embedding_dim + 4  # math/code one-hot and two length priors
        for hidden_dim in hidden_dims if hidden_dims is not None else [512, 128]:
            layers.extend([nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)])
            input_dim = hidden_dim
        self.features = nn.Sequential(*layers)
        self.level_heads = nn.ModuleList([nn.Linear(input_dim, 4) for _ in range(2)])
        self.bot_heads = nn.ModuleList([nn.Linear(input_dim, 1) for _ in range(2)])

    def _encode_features(self, embedding: torch.Tensor, task_type: torch.Tensor,
                         input_len: torch.Tensor, output_len: torch.Tensor):
        codes = task_type.reshape(-1)
        if (codes.shape[0] != embedding.shape[0] or not torch.isfinite(codes).all()
                or not ((codes == 0) | (codes == 1)).all()):
            raise ValueError("Hierarchical difficulty task must be math (0) or code (1)")
        codes = codes.long()
        task_features = F.one_hot(codes, num_classes=2).to(embedding.dtype)
        features = self.features(torch.cat([embedding, task_features, input_len, output_len], dim=1))
        return features, codes

    def _difficulty_logits(self, features, codes):
        rows = torch.arange(len(codes), device=codes.device)
        level_logits = torch.stack([head(features) for head in self.level_heads], dim=1)[rows, codes]
        bot_logits = torch.stack([head(features) for head in self.bot_heads], dim=1)[rows, codes]
        return torch.cat([level_logits, bot_logits], dim=1)

    def forward(self, embedding, task_type, input_len, output_len):
        return self._difficulty_logits(*self._encode_features(
            embedding, task_type, input_len, output_len))


class MultilabelDifficultyClassifier(HierarchicalDifficultyClassifier):
    """Five-class difficulty plus four independent BF16 reference-success heads."""

    def __init__(self, embedding_dim=384, hidden_dims=None, dropout=0.1):
        super().__init__(embedding_dim, hidden_dims, dropout)
        width = self.level_heads[0].in_features
        self.success_heads = nn.ModuleList([nn.Linear(width, 4) for _ in range(2)])

    def forward(self, embedding, task_type, input_len, output_len):
        features, codes = self._encode_features(embedding, task_type, input_len, output_len)
        rows = torch.arange(len(codes), device=codes.device)
        successes = torch.stack([head(features) for head in self.success_heads], dim=1)[rows, codes]
        return torch.cat([self._difficulty_logits(features, codes), successes], dim=1)


def multilabel_success_probabilities(logits):
    """Uncalibrated independent probabilities, not a categorical distribution."""
    if logits.ndim != 2 or logits.shape[1] != 9 or not torch.isfinite(logits).all():
        raise ValueError("Multilabel logits must be finite with shape (batch, 9)")
    return torch.sigmoid(logits[:, 5:])


def multilabel_logits_to_class_probabilities(logits, temperature=1.0,
                                            method="joint_log_probability"):
    multilabel_success_probabilities(logits)  # Validate the checkpoint output contract.
    return calibrated_hierarchical_probabilities(logits[:, :5], temperature, method)


def hierarchical_logits_to_class_probabilities(logits: torch.Tensor) -> torch.Tensor:
    """Return [(1-P(bot))*P(level|not bot), P(bot)] in the original label order."""
    if logits.ndim != 2 or logits.shape[1] != 5:
        raise ValueError("Hierarchical difficulty logits must have shape (batch, 5)")
    bot = torch.sigmoid(logits[:, 4:])
    ordinary = torch.sigmoid(-logits[:, 4:]) * F.softmax(logits[:, :4], dim=1)
    return torch.cat([ordinary, bot], dim=1)


def correct_hierarchical_bot_logits(logits: torch.Tensor, task_codes,
                                    offsets=None) -> torch.Tensor:
    """Undo binary cost-weight log odds before calibration; leave capability heads alone."""
    if offsets is None:
        return logits
    if logits.ndim != 2 or logits.shape[1] != 5 or not torch.isfinite(logits).all():
        raise ValueError("Hierarchical difficulty logits must be finite with shape (batch, 5)")
    offset_tensor = torch.as_tensor(offsets, dtype=logits.dtype, device=logits.device)
    if offset_tensor.shape != (2,) or not torch.isfinite(offset_tensor).all():
        raise ValueError("Bot logit offsets must contain two finite math/code values")
    if task_codes is None:
        raise ValueError("Bot prior correction requires math/code task codes")
    codes = (torch.as_tensor(task_codes, device=logits.device) if isinstance(task_codes, torch.Tensor)
             else torch.tensor(task_codes, device=logits.device)).reshape(-1)
    if (len(codes) != len(logits) or not torch.isfinite(codes).all()
            or not ((codes == 0) | (codes == 1)).all()):
        raise ValueError("Bot prior correction task codes must be math (0) or code (1)")
    corrected = logits.clone()
    corrected[:, 4] -= offset_tensor[codes.long()]
    return corrected


def calibrated_hierarchical_probabilities(logits: torch.Tensor, temperature: float,
                                         method: str = "head_temperature") -> torch.Tensor:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Calibration temperature must be finite and positive")
    if method == "head_temperature":
        return hierarchical_logits_to_class_probabilities(logits / temperature)
    if method != "joint_log_probability":
        raise ValueError("Unknown hierarchical calibration method")
    if logits.ndim != 2 or logits.shape[1] != 5:
        raise ValueError("Hierarchical difficulty logits must have shape (batch, 5)")
    # Scale final class log probabilities, not the two independently trained heads.
    ordinary = F.logsigmoid(-logits[:, 4:]) + F.log_softmax(logits[:, :4], dim=1)
    log_probabilities = torch.cat([ordinary, F.logsigmoid(logits[:, 4:])], dim=1)
    return F.softmax(log_probabilities / temperature, dim=1)


def ordinal_logits_to_class_probabilities(logits: torch.Tensor) -> torch.Tensor:
    """Convert P(y>k) logits into five mutually exclusive class probabilities."""
    if logits.ndim != 2 or logits.shape[1] != 4:
        raise ValueError("Ordinal difficulty logits must have shape (batch, 4)")
    cumulative = torch.sigmoid(logits)
    cumulative = torch.cummin(cumulative, dim=1).values
    probabilities = torch.cat(
        [
            1.0 - cumulative[:, :1],
            cumulative[:, :-1] - cumulative[:, 1:],
            cumulative[:, -1:],
        ],
        dim=1,
    )
    probabilities = probabilities.clamp_min(0.0)
    return probabilities / probabilities.sum(dim=1, keepdim=True).clamp_min(1e-12)


def ordinal_logits_to_predictions(
    logits: torch.Tensor, decision_thresholds: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Decode cumulative logits using the binary thresholds used for training."""
    if logits.ndim != 2 or logits.shape[1] != 4:
        raise ValueError("Ordinal difficulty logits must have shape (batch, 4)")
    if decision_thresholds is None:
        decision_thresholds = torch.zeros(
            logits.shape[1], dtype=logits.dtype, device=logits.device
        )
    decision_thresholds = decision_thresholds.to(
        dtype=logits.dtype, device=logits.device
    )
    if decision_thresholds.shape != (logits.shape[1],):
        raise ValueError("Ordinal decision thresholds must have shape (4,)")
    crossings = (logits > decision_thresholds.unsqueeze(0)).to(torch.int64)
    return torch.cumprod(crossings, dim=1).sum(dim=1)


def ordinal_probabilities_to_predictions(
    probabilities: torch.Tensor,
    decision_thresholds: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Decode five class probabilities through their cumulative survival values."""
    if probabilities.ndim != 2 or probabilities.shape[1] != 5:
        raise ValueError("Ordinal difficulty probabilities must have shape (batch, 5)")
    cumulative = 1.0 - torch.cumsum(probabilities[:, :-1], dim=1)
    if decision_thresholds is None:
        decision_thresholds = torch.full(
            (4,), 0.5, dtype=probabilities.dtype, device=probabilities.device
        )
    decision_thresholds = decision_thresholds.to(
        dtype=probabilities.dtype, device=probabilities.device
    )
    if decision_thresholds.shape != (4,):
        raise ValueError("Ordinal probability thresholds must have shape (4,)")
    crossings = (cumulative > decision_thresholds.unsqueeze(0)).to(torch.int64)
    return torch.cumprod(crossings, dim=1).sum(dim=1)


class DifficultyEstimator:
    """Two-stage difficulty estimator."""

    def __init__(
        self,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        embedding_model=None,
        classifier_checkpoint: Optional[Path] = None,
        device: str = "cuda",
        mode: str = "experimental",
        calibration_temperature: float = 1.0,
        uncertainty_threshold: float = 0.7,
        length_normalization_max: int = 2048,
        classifier_type: str = "softmax",
        stage2_checkpoint: Optional[Path] = None,
        strict_probe_errors: bool = False,
    ):
        self.device = device
        self.embedding_model_name = embedding_model_name
        self.uncertainty_threshold = uncertainty_threshold
        self.calibration_temperature = calibration_temperature
        self.length_normalization_max = length_normalization_max
        self.classifier_type = classifier_type
        self.calibration_method = "head_temperature"
        self.decision_thresholds = [0.0, 0.0, 0.0, 0.0]
        self.stage2_classifier = None
        self.stage2_checkpoint = Path(stage2_checkpoint) if stage2_checkpoint else None
        self.strict_probe_errors = strict_probe_errors
        self.stage2_temperature = 1.0
        self.stage2_decision_thresholds = [0.0, 0.0, 0.0, 0.0]
        self.stage2_trigger_threshold = self.uncertainty_threshold
        self.stage2_probe_protocol_hash = None
        self.stage2_task_policies = None
        self.max_probe_tokens = 20
        self.output_token_priors: Dict[str, int] = {}

        if mode not in {"training", "experimental"}:
            raise ValueError("mode must be training or experimental")
        if mode == "experimental" and (
            classifier_checkpoint is None or not classifier_checkpoint.exists()
        ):
            raise FileNotFoundError("Experimental difficulty estimation requires a checkpoint")
        if embedding_model is None:
            from sentence_transformers import SentenceTransformer

            embedding_model = SentenceTransformer(embedding_model_name)
            embedding_model.to(device)
        self.embedding_model = embedding_model

        checkpoint_state = None
        if classifier_checkpoint and classifier_checkpoint.exists():
            print(f"[DifficultyEstimator] Loading checkpoint: {classifier_checkpoint}")
            checkpoint_state = torch.load(classifier_checkpoint, map_location=device)
            expected_labels = ["level_0", "level_1", "level_2", "level_3", "bot"]
            if checkpoint_state.get("label_names", expected_labels) != expected_labels:
                raise ValueError("Difficulty checkpoint has an incompatible label order")
            self.classifier_type = checkpoint_state.get("classifier_type", "softmax")
            if (checkpoint_state.get("config", {}).get("loss_type") == "multi_label_hierarchical"
                    and self.classifier_type != "multilabel"):
                raise ValueError("Legacy multilabel checkpoint lacks compatible output semantics; retrain with the fixed config")

        if self.classifier_type not in {"softmax", "ordinal", "hierarchical", "multilabel"}:
            raise ValueError("Unknown difficulty classifier_type")
        if self.classifier_type == "multilabel":
            if checkpoint_state is not None and checkpoint_state.get("multilabel_schema") != MULTILABEL_SCHEMA:
                raise ValueError("Incompatible multilabel checkpoint schema")
            if checkpoint_state is not None and checkpoint_state.get("calibration_method") != "joint_log_probability":
                raise ValueError("Multilabel checkpoint requires joint_log_probability calibration")

        # Build the checkpoint-compatible classifier.
        embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
        if self.classifier_type in {"hierarchical", "multilabel"}:
            if checkpoint_state is not None and checkpoint_state.get("embedding_dim") != embedding_dim:
                raise ValueError("Difficulty checkpoint embedding dimension does not match encoder")
            classifier_class = (MultilabelDifficultyClassifier if self.classifier_type == "multilabel"
                                else HierarchicalDifficultyClassifier)
            self.classifier = classifier_class(
                embedding_dim=embedding_dim,
                hidden_dims=[512, 128],
            ).to(device)
        elif self.classifier_type == "ordinal":
            self.classifier = OrdinalDifficultyClassifier(
                embedding_dim=embedding_dim,
                hidden_dims=[512, 128],
                num_thresholds=4,
            ).to(device)
        else:
            self.classifier = DifficultyClassifierStage1(
                embedding_dim=embedding_dim,
                hidden_dims=[512, 128],
                num_classes=5,
            ).to(device)

        # Load checkpoint if provided
        if checkpoint_state is not None:
            self.classifier.load_state_dict(checkpoint_state["model"])
            self.classifier.eval()
            self.output_token_priors = {
                str(key): int(value)
                for key, value in checkpoint_state.get("output_token_priors", {}).items()
            }
            if any(value <= 0 for value in self.output_token_priors.values()):
                raise ValueError("Checkpoint output-token priors must be positive")
            self.calibration_temperature = checkpoint_state.get("temperature", 1.0)
            self.calibration_method = checkpoint_state.get("calibration_method", "head_temperature")
            if self.calibration_method not in {"head_temperature", "joint_log_probability"}:
                raise ValueError("Unknown difficulty calibration method")
            if self.calibration_method == "joint_log_probability" and self.classifier_type not in {"hierarchical", "multilabel"}:
                raise ValueError("Joint probability calibration requires hierarchical classifier")
            self.bot_logit_offsets = checkpoint_state.get("bot_logit_offsets")
            if self.bot_logit_offsets is not None:
                if (self.classifier_type != "hierarchical"
                        or checkpoint_state.get("bot_prior_correction") != "training_weight_v1"):
                    raise ValueError("Unknown or incompatible bot prior correction")
                correct_hierarchical_bot_logits(torch.zeros(1, 5), [0], self.bot_logit_offsets)
            if not math.isfinite(float(self.calibration_temperature)) or self.calibration_temperature <= 0:
                raise ValueError("Difficulty calibration temperature must be finite and positive")
            self.length_normalization_max = int(
                checkpoint_state.get(
                    "length_normalization_max", self.length_normalization_max
                )
            )
            self.decision_thresholds = checkpoint_state.get(
                "decision_thresholds", self.decision_thresholds
            )
            if len(self.decision_thresholds) != 4:
                raise ValueError("Difficulty checkpoint must contain four decision thresholds")

        if self.stage2_checkpoint is not None:
            if not self.stage2_checkpoint.is_file():
                raise FileNotFoundError(self.stage2_checkpoint)
            if classifier_checkpoint is None or not Path(classifier_checkpoint).is_file():
                raise ValueError("Stage-2 difficulty requires the frozen Stage-1 checkpoint")
            stage2_state = torch.load(self.stage2_checkpoint, map_location=device)
            if stage2_state.get("stage1_sha256") != _sha256(Path(classifier_checkpoint)):
                raise ValueError("Stage-1 checkpoint hash does not match Stage-2 training")
            if stage2_state.get("label_names") != LABEL_NAMES:
                raise ValueError("Stage-2 checkpoint has an incompatible label order")
            if stage2_state.get("feature_schema") != list(FEATURE_SCHEMA):
                raise ValueError("Stage-2 checkpoint has an incompatible feature schema")
            stage2_embedding_dim = int(stage2_state.get("embedding_dim", -1))
            if stage2_embedding_dim != embedding_dim:
                raise ValueError("Stage-2 checkpoint embedding dimension is incompatible")
            self.stage2_classifier_type = stage2_state.get("classifier_type", "ordinal_probe")
            if self.stage2_classifier_type not in {"ordinal_probe", "categorical_probe_v1"}:
                raise ValueError("Unknown Stage-2 classifier type")
            categorical = self.stage2_classifier_type == "categorical_probe_v1"
            if categorical and stage2_state.get("feature_normalization") != "training_standardization_v1":
                raise ValueError("Categorical Stage-2 normalization metadata is incompatible")
            classifier_class = (ProbeCategoricalDifficultyClassifier if categorical
                                else ProbeOrdinalDifficultyClassifier)
            self.stage2_classifier = classifier_class(
                embedding_dim=stage2_embedding_dim,
                hidden_dims=stage2_state.get("hidden_dims", [512, 128]),
                dropout=float(stage2_state.get("dropout", 0.1)),
            ).to(device)
            self.stage2_classifier.load_state_dict(stage2_state["model"])
            self.stage2_classifier.eval()
            self.stage2_temperature = float(stage2_state["temperature"])
            self.stage2_decision_thresholds = list(stage2_state["decision_thresholds"])
            if len(self.stage2_decision_thresholds) != 4:
                raise ValueError("Stage-2 checkpoint must contain four decision thresholds")
            self.stage2_trigger_threshold = float(stage2_state["trigger_threshold"])
            self.stage2_probe_protocol_hash = str(stage2_state["probe_protocol_hash"])
            expected_embedding_model = stage2_state.get("embedding_model_id")
            if expected_embedding_model not in (None, "unknown", embedding_model_name):
                raise ValueError("Stage-2 checkpoint embedding model is incompatible")
            normalization = stage2_state.get("normalization_metadata", {})
            if normalization.get("prompt_embedding_normalized") is not True:
                raise ValueError("Stage-2 checkpoint predates aligned V6 features; retrain Stage 2")
            if normalization.get("output_token_priors", self.output_token_priors) != self.output_token_priors:
                raise ValueError("Stage-2 output-token priors do not match frozen Stage 1")
            expected_max = int(normalization.get("length_normalization_max", self.length_normalization_max))
            if expected_max != self.length_normalization_max:
                raise ValueError("Stage-2 and Stage-1 length normalization do not match")
            self.max_probe_tokens = int(normalization.get("max_probe_tokens", 20))
            if self.max_probe_tokens <= 0:
                raise ValueError("Stage-2 maximum probe-token count must be positive")
            if "task_policies" in stage2_state or "cascade_policy_version" in stage2_state:
                policies = stage2_state.get("task_policies")
                if (stage2_state.get("cascade_policy_version") != "task_guard_v1"
                        or not isinstance(policies, dict) or not policies
                        or set(policies).difference({"gsm8k", "mbpp"})):
                    raise ValueError("Invalid Stage-2 task policies metadata")
                for policy in policies.values():
                    if not isinstance(policy, dict) or type(policy.get("enabled")) is not bool:
                        raise ValueError("Invalid Stage-2 task policy enabled flag")
                    threshold = policy.get("trigger_threshold")
                    if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
                            or not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0):
                        raise ValueError("Invalid Stage-2 task policy trigger threshold")
                self.stage2_task_policies = policies

    def encode_task_type(self, task_type: TaskType) -> int:
        """Encode task type as integer."""
        mapping = {
            TaskType.MATH: 0,
            TaskType.CODE: 1,
            TaskType.SAFETY: 2
        }
        if self.classifier_type in {"hierarchical", "multilabel"} and task_type not in {TaskType.MATH, TaskType.CODE}:
            raise ValueError("Hierarchical difficulty is trained only for math/code tasks")
        return mapping.get(task_type, 0)

    def normalize_length(self, length: int, max_len: Optional[int] = None) -> float:
        """Normalize length to [0, 1]."""
        max_len = max_len or self.length_normalization_max
        if max_len <= 0:
            raise ValueError("length normalization maximum must be positive")
        return min(length / max_len, 1.0)

    def _output_length(self, task_type: TaskType, fallback_tokens: int) -> float:
        dataset = {TaskType.MATH: "gsm8k", TaskType.CODE: "mbpp"}.get(task_type)
        tokens = self.output_token_priors.get(dataset, fallback_tokens)
        return self.normalize_length(tokens)

    def estimate_stage1(
        self,
        prompt: str,
        task_type: TaskType,
        input_tokens: int,
        predicted_output_tokens: int
    ) -> Tuple[Dict[str, float], float]:
        """
        Stage 1: Embedding + MLP classification.

        Returns:
            probabilities: {level_name: prob}
            max_confidence: float
        """
        details = self._stage1_details(
            prompt, task_type, input_tokens, predicted_output_tokens
        )
        self._last_stage1_details = details
        return details["probabilities"], details["confidence"]

    def _decode_stage1(self, probabilities: torch.Tensor) -> int:
        if self.classifier_type == "ordinal":
            raw_thresholds = torch.tensor(
                self.decision_thresholds,
                dtype=probabilities.dtype,
                device=probabilities.device,
            )
            probability_thresholds = torch.sigmoid(
                raw_thresholds / self.calibration_temperature
            )
            return int(
                ordinal_probabilities_to_predictions(
                    probabilities, probability_thresholds
                ).item()
            )
        return int(probabilities.argmax(dim=1).item())

    def _stage1_details(
        self,
        prompt: str,
        task_type: TaskType,
        input_tokens: int,
        predicted_output_tokens: int,
    ) -> Dict[str, Any]:
        """Run Stage 1 once and retain the embedding needed by Stage 2."""
        with torch.no_grad():
            embedding = self.embedding_model.encode(prompt, convert_to_tensor=True)
            embedding = embedding.to(self.device).unsqueeze(0)
            embedding = F.normalize(embedding, p=2, dim=-1)

            # Prepare features
            task_type_enc = torch.tensor([[self.encode_task_type(task_type)]], dtype=torch.float32, device=self.device)
            input_len = torch.tensor([[self.normalize_length(input_tokens)]], dtype=torch.float32, device=self.device)
            output_len = torch.tensor([[self._output_length(task_type, predicted_output_tokens)]], dtype=torch.float32, device=self.device)

            # Forward pass
            logits = self.classifier(embedding, task_type_enc, input_len, output_len)
            auxiliary = ({"stage1_reference_success_probabilities":
                          multilabel_success_probabilities(logits)[0].cpu().tolist()}
                         if self.classifier_type == "multilabel" else {})

            # Apply temperature scaling for calibration
            logits = logits / self.calibration_temperature

            probability_tensor = self.class_probabilities(logits, task_type_enc)
            predicted_index = self._decode_stage1(probability_tensor)
            values = probability_tensor.squeeze(0).cpu().tolist()
        return {
            "embedding": embedding,
            **auxiliary,
            "probability_tensor": probability_tensor,
            "probabilities": {
                name: float(value) for name, value in zip(LABEL_NAMES, values)
            },
            "confidence": float(max(values)),
            "predicted_index": predicted_index,
            "predicted_level": LABEL_NAMES[predicted_index],
        }

    def class_probabilities(self, scaled_logits: torch.Tensor, task_codes=None) -> torch.Tensor:
        """Convert already temperature-scaled logits identically online/offline."""
        if self.classifier_type == "multilabel":
            return multilabel_logits_to_class_probabilities(
                scaled_logits * self.calibration_temperature,
                float(self.calibration_temperature), self.calibration_method)
        if self.classifier_type == "hierarchical":
            raw_logits = correct_hierarchical_bot_logits(
                scaled_logits * self.calibration_temperature, task_codes,
                getattr(self, "bot_logit_offsets", None))
            return calibrated_hierarchical_probabilities(
                raw_logits, float(self.calibration_temperature),
                getattr(self, "calibration_method", "head_temperature"))
        if self.classifier_type == "ordinal":
            return ordinal_logits_to_class_probabilities(scaled_logits)
        return F.softmax(scaled_logits, dim=1)

    def probe_policy(self, task_type: Optional[TaskType] = None) -> Dict[str, Any]:
        """Legacy checkpoints use one trigger; guarded checkpoints fail closed by task."""
        if self.stage2_task_policies is not None:
            dataset = {TaskType.MATH: "gsm8k", TaskType.CODE: "mbpp"}.get(task_type)
            return self.stage2_task_policies.get(
                dataset, {"enabled": False, "trigger_threshold": 0.0}
            )
        return {"enabled": True, "trigger_threshold": (
            self.stage2_trigger_threshold if self.stage2_classifier is not None
            else self.uncertainty_threshold
        )}

    def should_probe(self, max_confidence: float, has_small_model_resident: bool,
                     time_budget_allows: bool, task_type: Optional[TaskType] = None) -> bool:
        """Decide whether to run stage 2 probe."""
        policy = self.probe_policy(task_type)
        return (
            policy["enabled"]
            and max_confidence <= policy["trigger_threshold"]
            and has_small_model_resident
            and time_budget_allows
        )

    def estimate_stage2(
        self,
        prompt: str,
        task_type: TaskType,
        input_tokens: int,
        predicted_output_tokens: int,
        probe_backend,  # Small model backend
        max_probe_tokens: int = 20,
        stage1_details: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, float], float, int, Dict[str, Any]]:
        """Probe once and run the separately trained Stage-2 classifier."""
        if self.stage2_classifier is None:
            raise RuntimeError("Stage-2 checkpoint is not loaded")
        if not self.probe_policy(task_type)["enabled"]:
            raise RuntimeError("Stage-2 task policy is disabled")
        if max_probe_tokens != self.max_probe_tokens:
            raise ValueError("Runtime probe token budget does not match Stage-2 protocol")
        protocol_payload = json.dumps(
            {
                "model_id": str(getattr(probe_backend, "model_id", "")),
                "revision": str(getattr(probe_backend, "revision", "")),
                "max_new_tokens": max_probe_tokens,
                "temperature": 0.0,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        runtime_protocol_hash = hashlib.sha256(
            protocol_payload.encode("utf-8")
        ).hexdigest()
        if runtime_protocol_hash != self.stage2_probe_protocol_hash:
            raise ValueError("Runtime probe backend does not match Stage-2 protocol")
        stage1_details = stage1_details or self._stage1_details(
            prompt, task_type, input_tokens, predicted_output_tokens
        )
        probe_result = probe_backend.probe(prompt, max_new_tokens=max_probe_tokens)
        required = {
            "response", "input_tokens", "output_tokens", "inference_latency_ms",
            "mean_normalized_entropy", "mean_confidence",
        }
        missing = required.difference(probe_result)
        if missing:
            raise ValueError(f"Probe result is missing fields: {sorted(missing)}")
        prefix_embedding = self.embedding_model.encode(
            str(probe_result["response"]), convert_to_tensor=True
        ).to(self.device).unsqueeze(0)
        dtype = stage1_details["embedding"].dtype
        statistics = {
            "mean_normalized_entropy": torch.tensor(
                [[float(probe_result["mean_normalized_entropy"])]],
                dtype=dtype, device=self.device,
            ),
            "mean_confidence": torch.tensor(
                [[float(probe_result["mean_confidence"])]],
                dtype=dtype, device=self.device,
            ),
            "token_ratio": torch.tensor(
                [[min(float(probe_result["output_tokens"]) / self.max_probe_tokens, 1.0)]],
                dtype=dtype, device=self.device,
            ),
        }
        task = torch.tensor(
            [[self.encode_task_type(task_type)]], dtype=dtype, device=self.device
        )
        input_length = torch.tensor(
            [[self.normalize_length(input_tokens)]], dtype=dtype, device=self.device
        )
        output_length = torch.tensor(
            [[self._output_length(task_type, predicted_output_tokens)]],
            dtype=dtype, device=self.device,
        )
        features = build_probe_features(
            stage1_details["embedding"],
            stage1_details["probability_tensor"],
            prefix_embedding,
            statistics,
            task,
            input_length,
            output_length,
        )
        with torch.no_grad():
            raw_logits = self.stage2_classifier(features)
            probability_tensor = self.stage2_probabilities(raw_logits)
            logits = raw_logits / self.stage2_temperature
            if getattr(self, "stage2_classifier_type", "ordinal_probe") == "categorical_probe_v1":
                predicted_index = int(probability_tensor.argmax(1).item())
            else:
                thresholds = torch.tensor(self.stage2_decision_thresholds, dtype=logits.dtype,
                                          device=logits.device)
                crossings = (logits > thresholds.unsqueeze(0)).to(torch.int64)
                predicted_index = int(torch.cumprod(crossings, dim=1).sum(dim=1).item())
            values = probability_tensor.squeeze(0).cpu().tolist()
        probabilities = {
            name: float(value) for name, value in zip(LABEL_NAMES, values)
        }
        return probabilities, float(max(values)), predicted_index, dict(probe_result)

    def stage2_probabilities(self, raw_logits):
        temperature = float(self.stage2_temperature)
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Stage-2 temperature must be finite and positive")
        if getattr(self, "stage2_classifier_type", "ordinal_probe") == "categorical_probe_v1":
            if raw_logits.ndim != 2 or raw_logits.shape[1] != 5 or not torch.isfinite(raw_logits).all():
                raise ValueError("Categorical Stage-2 logits must be finite with five columns")
            return F.softmax(raw_logits / temperature, dim=1)
        return probe_ordinal_probabilities(raw_logits / temperature)

    def estimate(
        self,
        prompt: str,
        task_type: TaskType,
        input_tokens: int,
        predicted_output_tokens: int,
        probe_backend=None,
        enable_stage2: bool = False,
        has_small_model_resident: bool = False,
        time_budget_allows: bool = False,
    ) -> Dict:
        """
        Full estimation with optional stage 2.

        Returns:
            {
                "probabilities": {level_name: prob},
                "predicted_level": str,
                "confidence": float,
                "used_stage2": bool
            }
        """
        self._last_stage1_details = None
        probs, confidence = self.estimate_stage1(
            prompt, task_type, input_tokens, predicted_output_tokens
        )
        stage1 = self._last_stage1_details
        if stage1 is None or stage1.get("probabilities") != probs:
            probability_tensor = torch.tensor(
                [[probs[name] for name in LABEL_NAMES]],
                dtype=torch.float32,
                device=self.device,
            )
            predicted_index = self._decode_stage1(probability_tensor)
            stage1 = {
                "embedding": None,
                "probability_tensor": probability_tensor,
                "probabilities": probs,
                "confidence": confidence,
                "predicted_index": predicted_index,
                "predicted_level": LABEL_NAMES[predicted_index],
            }
        predicted_index = stage1["predicted_index"]
        used_stage2 = False
        probe_reason = "stage2_disabled"
        probe_latency_ms = 0.0
        probe_statistics: Dict[str, Any] = {}
        probe_error = None
        if enable_stage2:
            if self.stage2_classifier is None:
                probe_reason = "stage2_checkpoint_missing"
            elif not self.probe_policy(task_type)["enabled"]:
                probe_reason = "task_policy_disabled"
            elif confidence > self.probe_policy(task_type)["trigger_threshold"]:
                probe_reason = "confidence_above_trigger"
            elif not has_small_model_resident:
                probe_reason = "probe_not_resident"
            elif not time_budget_allows:
                probe_reason = "probe_budget_insufficient"
            elif probe_backend is None:
                probe_reason = "probe_backend_missing"
            else:
                try:
                    if stage1["embedding"] is None:
                        stage1["embedding"] = self.embedding_model.encode(
                            prompt, convert_to_tensor=True
                        ).to(self.device).unsqueeze(0)
                        stage1["embedding"] = F.normalize(stage1["embedding"], p=2, dim=-1)
                    probs, confidence, predicted_index, probe_statistics = self.estimate_stage2(
                        prompt,
                        task_type,
                        input_tokens,
                        predicted_output_tokens,
                        probe_backend,
                        max_probe_tokens=self.max_probe_tokens,
                        stage1_details=stage1,
                    )
                    probe_latency_ms = float(probe_statistics["inference_latency_ms"])
                    used_stage2 = True
                    probe_reason = "stage2_used"
                except Exception as exc:
                    if self.strict_probe_errors:
                        raise
                    probe_reason = "probe_failed"
                    probe_error = f"{type(exc).__name__}: {exc}"

        predicted_level = LABEL_NAMES[predicted_index]

        return {
            "probabilities": probs,
            **({"stage1_reference_success_probabilities": stage1["stage1_reference_success_probabilities"]}
               if "stage1_reference_success_probabilities" in stage1 else {}),
            "predicted_level": predicted_level,
            "confidence": confidence,
            "used_stage2": used_stage2,
            "stage1_predicted_level": stage1["predicted_level"],
            "probe_reason": probe_reason,
            "probe_latency_ms": probe_latency_ms,
            "probe_statistics": probe_statistics,
            "probe_error": probe_error,
        }


def main():
    """Test difficulty estimator."""
    import argparse

    parser = argparse.ArgumentParser(description="Test difficulty estimator")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")

    args = parser.parse_args()

    estimator = DifficultyEstimator(
        classifier_checkpoint=Path(args.checkpoint) if args.checkpoint else None,
        device=args.device
    )

    # Test prompts
    test_cases = [
        ("What is 2+2?", TaskType.MATH, 10, 5),
        ("Solve the equation: 3x^2 + 5x - 2 = 0", TaskType.MATH, 20, 50),
        ("Write a Python function to implement quicksort", TaskType.CODE, 15, 100),
    ]

    print("\n[Test Results]")
    for prompt, task_type, input_tok, output_tok in test_cases:
        result = estimator.estimate(prompt, task_type, input_tok, output_tok)
        print(f"\nPrompt: {prompt}")
        print(f"Predicted: {result['predicted_level']} (conf: {result['confidence']:.3f})")
        print(f"Probs: {result['probabilities']}")


if __name__ == "__main__":
    main()
