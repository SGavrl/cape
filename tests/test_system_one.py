from cape.decisions import OrderedScoreResult
from cape.inference import ChoiceResult
from cape.system_one import evaluate_tasks


class StubAdapter:
    name = "stub"

    def judge(self, state, assertion):
        return float("supported" in state or "yes" in assertion)

    def judge_many(self, state, assertions):
        return [self.judge(state, assertion) for assertion in assertions]

    def choose(
        self,
        state,
        choices,
        assertion_template,
        minimum_probability=None,
        allow_none=False,
    ):
        del state, assertion_template, minimum_probability, allow_none
        scores = {choice: float(index == 1) for index, choice in enumerate(choices)}
        return choices[1], scores

    def score(self, state, levels, assertion_template):
        del state, levels, assertion_template
        raise NotImplementedError


def test_generic_harness_covers_boolean_choice_fanout_and_unsupported_score():
    tasks = [
        {
            "type": "boolean",
            "state": "supported fact",
            "assertion": "claim",
            "label": 1,
        },
        {
            "type": "choice",
            "state": "state",
            "choices": ["a", "b"],
            "answer": "b",
        },
        {
            "type": "fanout",
            "state": "state",
            "judgments": [
                {"assertion": "yes", "label": 1},
                {"assertion": "no", "label": 0},
            ],
        },
        {
            "type": "score",
            "state": "state",
            "levels": ["low", "high"],
            "answer_index": 1,
        },
    ]
    report = evaluate_tasks(StubAdapter(), tasks)
    assert report["boolean"]["accuracy"] == 1.0
    assert report["choice"]["accuracy"] == 1.0
    assert report["unsupported"] == 1
    assert report["malformed"] == 0


class TypedStubAdapter(StubAdapter):
    def choose(
        self,
        state,
        choices,
        assertion_template,
        minimum_probability=None,
        allow_none=False,
    ):
        del state, assertion_template, minimum_probability, allow_none
        return ChoiceResult(
            choice=choices[0],
            probability=0.8,
            scores={choices[0]: 0.8, choices[1]: 0.1},
            distribution={choices[0]: 0.9, choices[1]: 0.05},
            none_probability=0.05,
            choice_probability=0.9,
        )

    def score(self, state, levels, assertion_template):
        del state, assertion_template
        return OrderedScoreResult(
            level=levels[1],
            index=1,
            expected_index=1.0,
            expected_score=0.5,
            confidence=0.8,
            distribution={levels[0]: 0.1, levels[1]: 0.8, levels[2]: 0.1},
            cumulative_probabilities={levels[1]: 0.9, levels[2]: 0.1},
        )


def test_generic_harness_scores_typed_probability_distributions():
    tasks = [
        {
            "type": "choice",
            "state": "state",
            "choices": ["billing", "fraud"],
            "answer": "billing",
            "allow_none": True,
        },
        {
            "type": "score",
            "state": "state",
            "levels": ["low", "moderate", "high"],
            "answer_index": 1,
        },
    ]

    report = evaluate_tasks(TypedStubAdapter(), tasks)

    assert report["choice"]["accuracy"] == 1.0
    assert report["choice"]["nll"] > 0.0
    assert report["ordered_score"]["accuracy"] == 1.0
    assert report["ordered_score"]["nll"] > 0.0


class MalformedDistributionAdapter(TypedStubAdapter):
    def score(self, state, levels, assertion_template):
        result = super().score(state, levels, assertion_template)
        return OrderedScoreResult(
            **{
                **result.__dict__,
                "distribution": {
                    levels[0]: 0.8,
                    levels[1]: 0.8,
                    levels[2]: 0.1,
                },
            }
        )


def test_generic_harness_counts_invalid_distributions_as_malformed():
    report = evaluate_tasks(
        MalformedDistributionAdapter(),
        [
            {
                "type": "score",
                "state": "state",
                "levels": ["low", "moderate", "high"],
                "answer_index": 1,
            }
        ],
    )

    assert report["malformed"] == 1
    assert report["ordered_score"]["examples"] == 0
