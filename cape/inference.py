from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import torch
from transformers import AutoTokenizer

from .calibration import calibrated_probabilities, calibration_from_checkpoint
from .cape_model import SHARED_CONTEXT
from .checkpoints import (
    build_model_from_checkpoint,
    checkpoint_backbone,
)
from .decisions import (
    BooleanAnswer,
    BooleanQuestion,
    ChoiceQuestion,
    DecisionAnswer,
    DecisionQuestion,
    OrderedScoreQuestion,
    OrderedScoreResult,
    exclusive_choice_distribution,
    ordered_distribution,
)


@dataclass(frozen=True)
class ChoiceResult:
    choice: str | None
    probability: float
    scores: dict[str, float]
    distribution: dict[str, float] = field(default_factory=dict)
    none_probability: float | None = None
    choice_probability: float | None = None
    method: str = "independent_support"


@dataclass(frozen=True)
class EncodedContext:
    hidden_states: torch.Tensor
    attention_mask: torch.Tensor
    checkpoint_path: str | None


def _resolve_device(device: str | torch.device = "auto") -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class CAPE:
    """Calibrated Assertion Probability Estimator.

    ``judge`` estimates the probability that an assertion is warranted by the
    supplied context, allowing ordinary background knowledge. Plausibility or
    topical association alone is not support.
    """

    def __init__(
        self,
        model,
        tokenizer,
        *,
        device: torch.device,
        calibration: dict | None = None,
        max_length: int = 256,
        checkpoint_path: str | None = None,
        metadata: dict | None = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.calibration = calibration or {
            "method": "temperature",
            "temperature": 1.0,
        }
        self.max_length = int(max_length)
        self.checkpoint_path = checkpoint_path
        self.metadata = metadata or {}
        self.architecture = getattr(model, "architecture", "cross_encoder")
        self.inference_dtype: torch.dtype | None = None

    @property
    def temperature(self) -> float:
        if self.calibration.get("method") == "temperature":
            return float(self.calibration.get("temperature", 1.0))
        return 1.0

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        device: str | torch.device = "auto",
        max_length: int | None = None,
    ) -> "CAPE":
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"CAPE checkpoint not found: {checkpoint_path}")

        resolved_device = _resolve_device(device)
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        model_name = checkpoint_backbone(checkpoint)
        local_backbone = checkpoint_path.parent / "tokenizer"
        backbone_files = local_backbone if local_backbone.is_dir() else model_name
        tokenizer = AutoTokenizer.from_pretrained(backbone_files)
        model = build_model_from_checkpoint(checkpoint, backbone_files=backbone_files).to(resolved_device)
        model.eval()

        if resolved_device.type == "cuda":
            torch.set_float32_matmul_precision("high")

        metadata = {key: value for key, value in checkpoint.items() if key != "model"}
        return cls(
            model,
            tokenizer,
            device=resolved_device,
            calibration=calibration_from_checkpoint(checkpoint),
            max_length=(
                int(max_length)
                if max_length is not None
                else int(checkpoint.get("max_length", checkpoint.get("config", {}).get("max_length", 256)))
            ),
            checkpoint_path=str(checkpoint_path),
            metadata=metadata,
        )

    def _tokenize_pairs(
        self,
        contexts: Sequence[str],
        assertions: Sequence[str],
    ):
        return self.tokenizer(
            list(contexts),
            list(assertions),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )

    def _to_device(self, tokens):
        return {
            key: value.to(
                self.device,
                non_blocking=self.device.type == "cuda",
            )
            for key, value in tokens.items()
        }

    def _probabilities(self, logits):
        if not torch.isfinite(logits).all():
            raise RuntimeError("CAPE produced non-finite logits")
        return calibrated_probabilities(logits.float(), self.calibration)

    def _forward_pairs(self, tokens):
        if self.inference_dtype is None:
            return self.model(**tokens)
        if self.device.type != "cuda" or self.inference_dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("FP16/BF16 inference requires a CUDA device")
        with torch.autocast(device_type="cuda", dtype=self.inference_dtype):
            return self.model(**tokens)

    @torch.inference_mode()
    def judge(self, context: str, assertion: str) -> float:
        return self.judge_many(context, [assertion], batch_size=1)[0]

    @torch.inference_mode()
    def encode_context(self, context: str) -> EncodedContext:
        if self.architecture != SHARED_CONTEXT:
            raise RuntimeError(
                "encode_context is available only for shared-context checkpoints"
            )
        tokens = self._to_device(
            self.tokenizer(
                [context],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
            )
        )
        states, mask = self.model.encode_context_tokens(
            tokens["input_ids"], tokens["attention_mask"]
        )
        return EncodedContext(states, mask, self.checkpoint_path)

    @torch.inference_mode()
    def judge_encoded(
        self,
        encoded: EncodedContext,
        assertions: Sequence[str],
        *,
        batch_size: int = 64,
    ) -> list[float]:
        if self.architecture != SHARED_CONTEXT:
            raise RuntimeError(
                "judge_encoded is available only for shared-context checkpoints"
            )
        if encoded.checkpoint_path != self.checkpoint_path:
            raise ValueError("encoded context belongs to a different checkpoint")
        assertions = list(assertions)
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        probabilities = []
        for start in range(0, len(assertions), batch_size):
            batch = assertions[start : start + batch_size]
            tokens = self._to_device(
                self.tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                )
            )
            assertion_states, _ = self.model.encode_assertion_tokens(
                tokens["input_ids"], tokens["attention_mask"]
            )
            logits = self.model.score_encoded(
                encoded.hidden_states,
                encoded.attention_mask,
                assertion_states,
            )
            probabilities.extend(self._probabilities(logits).cpu().tolist())
        return [float(value) for value in probabilities]

    @torch.inference_mode()
    def judge_many(
        self,
        context: str,
        assertions: Sequence[str],
        *,
        batch_size: int = 64,
    ) -> list[float]:
        assertions = list(assertions)
        if not assertions:
            return []
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if self.architecture == SHARED_CONTEXT:
            return self.judge_encoded(
                self.encode_context(context),
                assertions,
                batch_size=batch_size,
            )

        probabilities = []
        for start in range(0, len(assertions), batch_size):
            batch_assertions = assertions[start : start + batch_size]
            tokens = self._to_device(
                self._tokenize_pairs(
                    [context] * len(batch_assertions),
                    batch_assertions,
                )
            )
            probabilities.extend(
                self._probabilities(self._forward_pairs(tokens)).cpu().tolist()
            )
        return [float(value) for value in probabilities]

    @torch.inference_mode()
    def judge_pairs(
        self,
        contexts: Sequence[str],
        assertions: Sequence[str],
        *,
        batch_size: int = 64,
        sort_by_length: bool = False,
    ) -> list[float]:
        """Score aligned context/assertion pairs for evidence reranking."""
        contexts, assertions = list(contexts), list(assertions)
        if len(contexts) != len(assertions):
            raise ValueError("contexts and assertions must have equal length")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if not contexts:
            return []
        if self.architecture == SHARED_CONTEXT:
            return [self.judge(context, assertion)
                    for context, assertion in zip(contexts, assertions)]
        if sort_by_length:
            encoded = self.tokenizer(contexts, assertions, truncation=True,
                                     max_length=self.max_length, padding=False)
            lengths = [len(row) for row in encoded["input_ids"]]
            order = sorted(range(len(contexts)), key=lambda i: (lengths[i], i))
            probabilities = [0.0] * len(contexts)
            for start in range(0, len(order), batch_size):
                indices = order[start:start + batch_size]
                width = max(lengths[i] for i in indices)
                tokens = {
                    key: torch.tensor([
                        encoded[key][i] + [self.tokenizer.pad_token_id if key == "input_ids" else 0]
                        * (width - lengths[i]) for i in indices
                    ], dtype=torch.long)
                    for key in encoded
                }
                logits = self._forward_pairs(self._to_device(tokens))
                scores = self._probabilities(logits).cpu().tolist()
                for index, value in zip(indices, scores):
                    probabilities[index] = float(value)
            return probabilities
        probabilities = []
        for start in range(0, len(contexts), batch_size):
            tokens = self._to_device(self._tokenize_pairs(
                contexts[start:start + batch_size],
                assertions[start:start + batch_size],
            ))
            probabilities.extend(self._probabilities(self._forward_pairs(tokens)).cpu().tolist())
        return [float(value) for value in probabilities]

    def choose(
        self,
        context: str,
        choices: Sequence[str],
        *,
        assertion_template: str = "The appropriate category is {choice}.",
        batch_size: int = 64,
        minimum_probability: float | None = None,
        allow_none: bool = False,
    ) -> ChoiceResult:
        choices = list(choices)
        if not choices:
            raise ValueError("choices must not be empty")
        if minimum_probability is not None and not 0.0 <= minimum_probability <= 1.0:
            raise ValueError("minimum_probability must be in [0, 1]")
        assertions = [assertion_template.format(choice=choice) for choice in choices]
        probabilities = self.judge_many(
            context,
            assertions,
            batch_size=batch_size,
        )
        scores = dict(zip(choices, probabilities, strict=True))
        distribution, none_probability = exclusive_choice_distribution(
            scores,
            include_none=allow_none,
        )
        best_choice = max(scores, key=scores.get)
        probability = scores[best_choice]
        choice_probability = distribution[best_choice]
        if allow_none and none_probability > choice_probability:
            best_choice = None
            probability = none_probability
            choice_probability = none_probability
        if minimum_probability is not None and probability < minimum_probability:
            best_choice = None
        return ChoiceResult(
            choice=best_choice,
            probability=probability,
            scores=scores,
            distribution=distribution,
            none_probability=none_probability,
            choice_probability=choice_probability,
            method="exclusive_independent_events",
        )

    def score(
        self,
        context: str,
        levels: Sequence[str],
        *,
        assertion_template: str = "The appropriate level is at least {level}.",
        batch_size: int = 64,
    ) -> OrderedScoreResult:
        levels = tuple(levels)
        question = OrderedScoreQuestion(
            id="score",
            levels=levels,
            assertion_template=assertion_template,
        )
        assertions = [
            question.assertion_template.format(level=level)
            for level in levels[1:]
        ]
        raw = self.judge_many(context, assertions, batch_size=batch_size)
        distribution, cumulative = ordered_distribution(levels, raw)
        best_level = max(distribution, key=distribution.get)
        index = levels.index(best_level)
        expected_index = sum(
            level_index * distribution[level]
            for level_index, level in enumerate(levels)
        )
        return OrderedScoreResult(
            level=best_level,
            index=index,
            expected_index=expected_index,
            expected_score=expected_index / (len(levels) - 1),
            confidence=distribution[best_level],
            distribution=distribution,
            cumulative_probabilities=cumulative,
        )

    def answer_many(
        self,
        context: str,
        questions: Sequence[DecisionQuestion],
        *,
        batch_size: int = 64,
    ) -> dict[str, DecisionAnswer | ChoiceResult]:
        """Answer mixed typed questions with one flattened inference call."""

        questions = list(questions)
        identifiers = [question.id for question in questions]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("question ids must be unique")

        assertions = []
        spans = []
        for question in questions:
            start = len(assertions)
            if isinstance(question, BooleanQuestion):
                assertions.append(question.assertion)
            elif isinstance(question, ChoiceQuestion):
                assertions.extend(
                    question.assertion_template.format(choice=choice)
                    for choice in question.choices
                )
            elif isinstance(question, OrderedScoreQuestion):
                assertions.extend(
                    question.assertion_template.format(level=level)
                    for level in question.levels[1:]
                )
            else:
                raise TypeError(f"unsupported question type: {type(question)!r}")
            spans.append((start, len(assertions)))

        probabilities = self.judge_many(
            context,
            assertions,
            batch_size=batch_size,
        )
        answers: dict[str, DecisionAnswer | ChoiceResult] = {}
        for question, (start, stop) in zip(questions, spans, strict=True):
            values = probabilities[start:stop]
            if isinstance(question, BooleanQuestion):
                answers[question.id] = BooleanAnswer(float(values[0]))
            elif isinstance(question, ChoiceQuestion):
                scores = dict(zip(question.choices, values, strict=True))
                distribution, none_probability = exclusive_choice_distribution(
                    scores,
                    include_none=question.allow_none,
                )
                choice = max(distribution, key=distribution.get)
                choice_probability = distribution[choice]
                if (
                    question.allow_none
                    and none_probability is not None
                    and none_probability > choice_probability
                ):
                    choice = None
                    choice_probability = none_probability
                answers[question.id] = ChoiceResult(
                    choice=choice,
                    probability=(
                        choice_probability if choice is None else scores[choice]
                    ),
                    scores=scores,
                    distribution=distribution,
                    none_probability=none_probability,
                    choice_probability=choice_probability,
                    method="exclusive_independent_events",
                )
            else:
                distribution, cumulative = ordered_distribution(
                    question.levels,
                    list(values),
                )
                level = max(distribution, key=distribution.get)
                index = question.levels.index(level)
                expected_index = sum(
                    level_index * distribution[name]
                    for level_index, name in enumerate(question.levels)
                )
                answers[question.id] = OrderedScoreResult(
                    level=level,
                    index=index,
                    expected_index=expected_index,
                    expected_score=expected_index / (len(question.levels) - 1),
                    confidence=distribution[level],
                    distribution=distribution,
                    cumulative_probabilities=cumulative,
                )
        return answers

    def info(self) -> dict:
        return {
            "checkpoint": self.checkpoint_path,
            "cape_version": self.metadata.get("cape_version"),
            "architecture": self.architecture,
            "model_name": self.metadata.get(
                "backbone", self.metadata.get("model_name")
            ),
            "model_version": self.metadata.get("model_version"),
            "pooling": getattr(self.model, "pooling", "first_token"),
            "epoch": self.metadata.get("epoch"),
            "calibration": self.calibration,
            "temperature": self.temperature,
            "device": str(self.device),
            "max_length": self.max_length,
        }
