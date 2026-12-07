import pytest

from cape import (
    BooleanQuestion,
    ChoiceQuestion,
    OrderedScoreQuestion,
)
from cape.decisions import (
    exclusive_choice_distribution,
    ordered_distribution,
    project_nonincreasing,
)
from cape.inference import CAPE, ChoiceResult


class StubCAPE(CAPE):
    def __init__(self, probabilities):
        self.probabilities = list(probabilities)
        self.calls = []

    def judge_many(self, context, assertions, *, batch_size=64):
        self.calls.append((context, list(assertions), batch_size))
        count = len(assertions)
        result = self.probabilities[:count]
        self.probabilities = self.probabilities[count:]
        return result


def test_exclusive_choice_distribution_includes_none_event():
    distribution, none_probability = exclusive_choice_distribution(
        {"billing": 0.1, "fraud": 0.2},
        include_none=True,
    )

    assert sum(distribution.values()) + none_probability == pytest.approx(1.0)
    assert none_probability > max(distribution.values())


def test_ordered_distribution_projects_crossing_thresholds():
    projected = project_nonincreasing([0.2, 0.8, 0.4])
    distribution, cumulative = ordered_distribution(
        ("none", "low", "high", "critical"),
        [0.2, 0.8, 0.4],
    )

    assert projected == pytest.approx([0.5, 0.5, 0.4])
    assert list(cumulative.values()) == pytest.approx(projected)
    assert sum(distribution.values()) == pytest.approx(1.0)
    assert all(value >= 0.0 for value in distribution.values())


def test_score_returns_ordinal_distribution():
    cape = StubCAPE([0.8, 0.3])

    result = cape.score("state", ["low", "moderate", "high"])

    assert result.level == "moderate"
    assert result.index == 1
    assert result.distribution == pytest.approx(
        {"low": 0.2, "moderate": 0.5, "high": 0.3}
    )
    assert result.expected_score == pytest.approx(0.55)


def test_choice_can_select_none():
    cape = StubCAPE([0.1, 0.2])

    result = cape.choose("state", ["billing", "fraud"], allow_none=True)

    assert result.choice is None
    assert result.none_probability == pytest.approx(result.choice_probability)
    assert result.method == "exclusive_independent_events"


def test_answer_many_flattens_mixed_questions_once():
    cape = StubCAPE([0.9, 0.1, 0.2, 0.8, 0.3])
    questions = [
        BooleanQuestion("urgent", "The issue is urgent."),
        ChoiceQuestion("route", ("billing", "fraud"), allow_none=True),
        OrderedScoreQuestion("risk", ("low", "moderate", "high")),
    ]

    answers = cape.answer_many("state", questions, batch_size=8)

    assert len(cape.calls) == 1
    assert len(cape.calls[0][1]) == 5
    assert answers["urgent"].probability == pytest.approx(0.9)
    assert isinstance(answers["route"], ChoiceResult)
    assert answers["risk"].distribution == pytest.approx(
        {"low": 0.2, "moderate": 0.5, "high": 0.3}
    )


def test_typed_questions_reject_ambiguous_shapes():
    with pytest.raises(ValueError, match="unique"):
        ChoiceQuestion("route", ("billing", "billing"))
    with pytest.raises(ValueError, match="at least two"):
        OrderedScoreQuestion("risk", ("low",))
    with pytest.raises(ValueError, match="non-empty"):
        BooleanQuestion("", "The request is urgent.")
    with pytest.raises(ValueError, match="non-empty"):
        ChoiceQuestion("route", ("billing", ""))


def test_typed_questions_normalize_lists_to_immutable_tuples():
    choice = ChoiceQuestion("route", ["billing", "fraud"])
    score = OrderedScoreQuestion("risk", ["low", "high"])

    assert choice.choices == ("billing", "fraud")
    assert score.levels == ("low", "high")
