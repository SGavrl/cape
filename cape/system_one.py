from __future__ import annotations

import math
import statistics
import time
from dataclasses import dataclass
from typing import Protocol, Sequence

from .metrics import metrics_from_arrays


class DecisionAdapter(Protocol):
    name: str

    def judge(self, state: str, assertion: str) -> float: ...

    def judge_many(self, state: str, assertions: Sequence[str]) -> list[float]: ...

    def choose(
        self,
        state: str,
        choices: Sequence[str],
        assertion_template: str,
        minimum_probability: float | None,
        allow_none: bool,
    ): ...

    def score(
        self,
        state: str,
        levels: Sequence[str],
        assertion_template: str,
    ): ...


@dataclass
class CAPEAdapter:
    cape: object
    name: str = "cape"

    def judge(self, state, assertion):
        return self.cape.judge(state, assertion)

    def judge_many(self, state, assertions):
        return self.cape.judge_many(state, assertions)

    def choose(
        self,
        state,
        choices,
        assertion_template,
        minimum_probability=None,
        allow_none=False,
    ):
        return self.cape.choose(
            state,
            choices,
            assertion_template=assertion_template,
            minimum_probability=minimum_probability,
            allow_none=allow_none or minimum_probability is not None,
        )

    def score(self, state, levels, assertion_template):
        return self.cape.score(
            state,
            levels,
            assertion_template=assertion_template,
        )


def _percentile(values, amount):
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * amount
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    weight = position - lower
    return values[lower] * (1.0 - weight) + values[upper] * weight


def _validate_distribution(distribution, expected_keys, extra_probability=0.0):
    if not isinstance(distribution, dict):
        raise TypeError("probability distribution must be a dictionary")
    if set(distribution) != set(expected_keys):
        raise ValueError("probability distribution keys do not match labels")
    values = [float(distribution[key]) for key in expected_keys]
    values.append(float(extra_probability))
    if any(
        not math.isfinite(value) or not 0.0 <= value <= 1.0
        for value in values
    ):
        raise ValueError("distribution probabilities must be finite and in [0, 1]")
    if not math.isclose(sum(values), 1.0, abs_tol=1e-5):
        raise ValueError("probability distribution must sum to one")


def evaluate_tasks(adapter: DecisionAdapter, tasks):
    boolean_probabilities = []
    boolean_labels = []
    choice_correct = 0
    choice_total = 0
    choice_log_losses = []
    score_absolute_error = []
    score_correct = 0
    score_log_losses = []
    malformed = 0
    unsupported = 0
    latencies = []

    for task in tasks:
        started = time.perf_counter()
        try:
            task_type = task["type"]
            if task_type == "boolean":
                probability = float(
                    adapter.judge(task["state"], task["assertion"])
                )
                if not 0.0 <= probability <= 1.0:
                    raise ValueError("boolean probability outside [0, 1]")
                label = int(task["label"])
                if label not in {0, 1}:
                    raise ValueError("boolean label must be zero or one")
                boolean_probabilities.append(probability)
                boolean_labels.append(label)
            elif task_type == "fanout":
                assertions = [item["assertion"] for item in task["judgments"]]
                probabilities = adapter.judge_many(task["state"], assertions)
                if len(probabilities) != len(assertions):
                    raise ValueError("fanout result count mismatch")
                validated_probabilities = []
                validated_labels = []
                for probability, item in zip(
                    probabilities, task["judgments"], strict=True
                ):
                    probability = float(probability)
                    if not 0.0 <= probability <= 1.0:
                        raise ValueError("fanout probability outside [0, 1]")
                    label = int(item["label"])
                    if label not in {0, 1}:
                        raise ValueError("fanout label must be zero or one")
                    validated_probabilities.append(probability)
                    validated_labels.append(label)
                boolean_probabilities.extend(validated_probabilities)
                boolean_labels.extend(validated_labels)
            elif task_type == "choice":
                choice_result = adapter.choose(
                    task["state"],
                    task["choices"],
                    task.get(
                        "assertion_template",
                        "The appropriate category is {choice}.",
                    ),
                    task.get("minimum_probability"),
                    bool(task.get("allow_none", False)),
                )
                if isinstance(choice_result, tuple):
                    choice, scores = choice_result
                    distribution = None
                    none_probability = None
                else:
                    choice = choice_result.choice
                    scores = choice_result.scores
                    distribution = choice_result.distribution
                    none_probability = choice_result.none_probability
                if set(scores) != set(task["choices"]):
                    raise ValueError("choice score keys do not match choices")
                if any(
                    not math.isfinite(float(value))
                    or not 0.0 <= float(value) <= 1.0
                    for value in scores.values()
                ):
                    raise ValueError("choice support score outside [0, 1]")
                if choice is None and not (
                    task.get("allow_none", False)
                    or task.get("minimum_probability") is not None
                ):
                    raise ValueError(
                        "choice result selected an unavailable none event"
                    )
                if choice is not None and choice not in task["choices"]:
                    raise ValueError("choice result is not among choices")
                answer = task.get("answer")
                if answer is None and not task.get("allow_none", False):
                    raise ValueError("none answer requires allow_none")
                if answer is not None and answer not in task["choices"]:
                    raise ValueError("choice answer is not among choices")
                choice_log_loss = None
                if distribution is not None:
                    _validate_distribution(
                        distribution,
                        task["choices"],
                        none_probability or 0.0,
                    )
                    answer_probability = (
                        none_probability if answer is None else distribution[answer]
                    )
                    if answer_probability is None:
                        raise ValueError("choice result omitted none probability")
                    choice_log_loss = -math.log(
                        min(max(answer_probability, 1e-7), 1.0)
                    )
                choice_total += 1
                choice_correct += choice == answer
                if choice_log_loss is not None:
                    choice_log_losses.append(choice_log_loss)
            elif task_type == "score":
                score_result = adapter.score(
                    task["state"],
                    task["levels"],
                    task.get(
                        "assertion_template",
                        "The appropriate level is at least {level}.",
                    ),
                )
                if isinstance(score_result, int):
                    prediction = score_result
                    distribution = None
                else:
                    prediction = score_result.index
                    distribution = score_result.distribution
                if not isinstance(prediction, int) or not 0 <= prediction < len(
                    task["levels"]
                ):
                    raise ValueError("ordered score is not a valid level index")
                answer_index = int(task["answer_index"])
                if not 0 <= answer_index < len(task["levels"]):
                    raise ValueError("ordered answer is not a valid level index")
                score_log_loss = None
                if distribution is not None:
                    _validate_distribution(distribution, task["levels"])
                    answer_probability = distribution[task["levels"][answer_index]]
                    score_log_loss = -math.log(
                        min(max(answer_probability, 1e-7), 1.0)
                    )
                score_absolute_error.append(abs(prediction - answer_index))
                score_correct += prediction == answer_index
                if score_log_loss is not None:
                    score_log_losses.append(score_log_loss)
            else:
                raise ValueError(f"unknown task type: {task_type!r}")
        except NotImplementedError:
            unsupported += 1
        except (KeyError, TypeError, ValueError):
            malformed += 1
        finally:
            latencies.append(time.perf_counter() - started)

    return {
        "adapter": adapter.name,
        "tasks": len(tasks),
        "boolean": (
            metrics_from_arrays(boolean_probabilities, boolean_labels)
            if boolean_labels
            else None
        ),
        "choice": {
            "examples": choice_total,
            "accuracy": choice_correct / choice_total if choice_total else None,
            "nll": (
                statistics.mean(choice_log_losses)
                if choice_log_losses
                else None
            ),
        },
        "ordered_score": {
            "examples": len(score_absolute_error),
            "accuracy": (
                score_correct / len(score_absolute_error)
                if score_absolute_error
                else None
            ),
            "mean_absolute_level_error": (
                statistics.mean(score_absolute_error)
                if score_absolute_error
                else None
            ),
            "nll": (
                statistics.mean(score_log_losses)
                if score_log_losses
                else None
            ),
        },
        "unsupported": unsupported,
        "malformed": malformed,
        "externally_supplied_cost": getattr(adapter, "cost", None),
        "latency": {
            "median_ms": statistics.median(latencies) * 1000 if latencies else None,
            "p95_ms": _percentile(latencies, 0.95) * 1000 if latencies else None,
        },
    }
