from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TypeAlias


@dataclass(frozen=True)
class BooleanQuestion:
    id: str
    assertion: str

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("question id must be a non-empty string")
        if not isinstance(self.assertion, str) or not self.assertion.strip():
            raise ValueError("assertion must be a non-empty string")


@dataclass(frozen=True)
class ChoiceQuestion:
    id: str
    choices: tuple[str, ...]
    assertion_template: str = "The appropriate category is {choice}."
    allow_none: bool = False

    def __post_init__(self):
        object.__setattr__(self, "choices", tuple(self.choices))
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("question id must be a non-empty string")
        if not self.choices:
            raise ValueError("choices must not be empty")
        if any(
            not isinstance(choice, str) or not choice.strip()
            for choice in self.choices
        ):
            raise ValueError("choices must be non-empty strings")
        if len(set(self.choices)) != len(self.choices):
            raise ValueError("choices must be unique")
        if "{choice}" not in self.assertion_template:
            raise ValueError("choice assertion template must contain {choice}")


@dataclass(frozen=True)
class OrderedScoreQuestion:
    id: str
    levels: tuple[str, ...]
    assertion_template: str = "The appropriate level is at least {level}."

    def __post_init__(self):
        object.__setattr__(self, "levels", tuple(self.levels))
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("question id must be a non-empty string")
        if len(self.levels) < 2:
            raise ValueError("ordered scores require at least two levels")
        if any(
            not isinstance(level, str) or not level.strip()
            for level in self.levels
        ):
            raise ValueError("ordered levels must be non-empty strings")
        if len(set(self.levels)) != len(self.levels):
            raise ValueError("ordered score levels must be unique")
        if "{level}" not in self.assertion_template:
            raise ValueError("score assertion template must contain {level}")


DecisionQuestion: TypeAlias = (
    BooleanQuestion | ChoiceQuestion | OrderedScoreQuestion
)


@dataclass(frozen=True)
class BooleanAnswer:
    probability: float


@dataclass(frozen=True)
class OrderedScoreResult:
    level: str
    index: int
    expected_index: float
    expected_score: float
    confidence: float
    distribution: dict[str, float]
    cumulative_probabilities: dict[str, float]
    method: str = "cumulative_support"


DecisionAnswer: TypeAlias = BooleanAnswer | OrderedScoreResult


def exclusive_choice_distribution(
    scores: dict[str, float],
    *,
    include_none: bool,
) -> tuple[dict[str, float], float | None]:
    """Condition independent support scores on zero or one valid choice."""

    if not scores:
        raise ValueError("choice scores must not be empty")
    epsilon = 1e-7
    odds = {}
    for choice, probability in scores.items():
        probability = float(probability)
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError("choice probabilities must be finite and in [0, 1]")
        bounded = min(max(probability, epsilon), 1.0 - epsilon)
        odds[choice] = bounded / (1.0 - bounded)

    denominator = sum(odds.values()) + (1.0 if include_none else 0.0)
    distribution = {
        choice: value / denominator for choice, value in odds.items()
    }
    none_probability = 1.0 / denominator if include_none else None
    return distribution, none_probability


def project_nonincreasing(values: list[float]) -> list[float]:
    """Least-squares isotonic projection onto a nonincreasing sequence."""

    blocks: list[list[float]] = []
    for value in values:
        value = float(value)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("cumulative probabilities must be in [0, 1]")
        blocks.append([value, 1.0])
        while len(blocks) >= 2 and blocks[-2][0] < blocks[-1][0]:
            right_mean, right_weight = blocks.pop()
            left_mean, left_weight = blocks.pop()
            weight = left_weight + right_weight
            blocks.append(
                [
                    (left_mean * left_weight + right_mean * right_weight)
                    / weight,
                    weight,
                ]
            )

    projected = []
    for mean, weight in blocks:
        projected.extend([mean] * int(weight))
    return projected


def ordered_distribution(
    levels: tuple[str, ...],
    cumulative_probabilities: list[float],
) -> tuple[dict[str, float], dict[str, float]]:
    """Create a valid ordinal distribution from P(level >= boundary)."""

    if len(levels) < 2:
        raise ValueError("ordered scores require at least two levels")
    if len(cumulative_probabilities) != len(levels) - 1:
        raise ValueError("expected one cumulative probability per level boundary")
    projected = project_nonincreasing(cumulative_probabilities)
    masses = [1.0 - projected[0]]
    masses.extend(
        projected[index - 1] - projected[index]
        for index in range(1, len(projected))
    )
    masses.append(projected[-1])
    distribution = dict(zip(levels, masses, strict=True))
    cumulative = dict(zip(levels[1:], projected, strict=True))
    return distribution, cumulative
