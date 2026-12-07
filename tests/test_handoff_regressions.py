"""Verifier regressions copied from the working checkout for shipped behavior."""
import json
from pathlib import Path
from cape.handoff import HandoffVerifier, render_handoff


def _session(name):
    return json.loads((Path(__file__).parents[1] / "examples" / name).read_text())


def test_cache_confounded_vs_controlled():
    verifier = HandoffVerifier()
    confused = verifier.verify(_session("handoff_cache_confounded.json"))
    controlled = verifier.verify(_session("handoff_cache_controlled.json"))
    assert [x["verdict"] for x in confused["findings"]] == ["supported", "open_hypothesis"]
    assert controlled["findings"][0]["verdict"] == "supported"
    assert controlled["findings"][0]["source_event_ids"] == ["run-1", "run-2", "run-3"]


def test_skipped_test_is_not_passed_and_revision_is_respected():
    session = {"id": "tests", "current_revision": "b2", "events": [
        {"id": "old", "kind": "tool", "revision": "a1", "output": "1 passed", "result": {"test": "case", "status": "passed"}},
        {"id": "skip", "kind": "tool", "revision": "b2", "output": "1 skipped, exit 0", "result": {"test": "case", "status": "skipped", "exit_code": 0}},
    ], "checks": {"wrong": {"type": "test_result", "test": "case"},
                  "skipped": {"type": "test_result", "test": "case"}},
    "handoff": {"text": "Test passed", "findings": [
        {"id": "wrong", "claim": "Test passed on b2", "evidence_ids": ["old"]},
        {"id": "skipped", "claim": "Test passed on b2", "evidence_ids": ["skip"]},
    ]}}
    results = HandoffVerifier().verify(session)["findings"]
    assert results[0]["verdict"] == "insufficient_evidence"
    assert results[1]["verdict"] == "contradicted"


def test_repeated_hypothesis_is_not_independent_evidence():
    session = {"id": "repeat", "events": [
        {"id": "claim", "kind": "summary", "output": "The parser is broken."},
    ], "handoff": {"text": "The parser is broken.", "findings": [
        {"id": "h", "claim": "The parser is broken.", "evidence_ids": ["claim"]}
    ]}}
    result = HandoffVerifier().verify(session)["findings"][0]
    assert result["verdict"] == "insufficient_evidence"
    assert result["source_event_ids"] == []


def test_missing_superseded_and_truncated_evidence_visible():
    class TinyModel:
        max_length = 8
        @staticmethod
        def tokenizer(context, claim, truncation=False):
            return {"input_ids": list(range(len((context + claim).split()) + 3))}
        def judge(self, context, claim):
            return 0.99

    session = {"id": "audit", "events": [
        {"id": "old", "kind": "tool", "output": "The old result passed.", "superseded_by": "new"},
        {"id": "new", "kind": "tool", "output": "The new result was not a completed test."},
    ], "handoff": {"text": "", "findings": [
        {"id": "missing", "claim": "It passed.", "evidence_ids": ["absent"]},
        {"id": "superseded", "claim": "It passed.", "evidence_ids": ["old"]},
        {"id": "long", "claim": "It passed.", "evidence_ids": ["new"]},
    ]}}
    report = HandoffVerifier(TinyModel()).verify(session)
    results = report["findings"]
    assert results[0]["missing_evidence_ids"] == ["absent"]
    assert results[1]["superseded_evidence_ids"] == ["old"]
    assert results[2]["truncated"] is True
    assert all(result["verdict"] != "supported" for result in results)
    rendered = render_handoff(report)
    assert "Missing event IDs: absent" in rendered
    assert "Superseded event IDs: old" in rendered
    assert "exceed the CAPE checkpoint input budget" in rendered


def test_retrieval_excludes_repeated_summary_and_marks_provenance():
    session = {"id": "retrieval", "events": [
        {"id": "tool-1", "kind": "tool", "output": "The parser test passed."},
        {"id": "summary-1", "kind": "summary", "output": "The parser test passed."},
    ], "handoff": {"text": "", "findings": [
        {"id": "f", "claim": "The parser test passed."},
    ]}}
    result = HandoffVerifier().verify(session)["findings"][0]
    assert result["evidence_selection"] == "retrieved"
    assert result["source_event_ids"] == ["tool-1"]
    assert result["passages"] == [{"event_id": "tool-1", "line": 1, "text": "The parser test passed."}]


def test_handoff_cannot_supply_its_own_structured_check():
    session = {"id": "untrusted", "current_revision": "r1", "events": [
        {"id": "tool", "kind": "tool", "revision": "r1", "output": "test passed",
         "result": {"type": "test", "test": "case", "status": "passed", "exit_code": 0}},
    ], "handoff": {"text": "", "findings": [
        {"id": "f", "claim": "A fix caused all tests to pass.", "evidence_ids": ["tool"],
         "check": {"type": "test_result", "test": "case"}},
    ]}}
    result = HandoffVerifier().verify(session)["findings"][0]
    assert result["verdict"] == "insufficient_evidence"


def test_joint_evidence_and_conflicting_structured_status():
    class RecordingModel:
        max_length = 256
        contexts = []

        @staticmethod
        def tokenizer(context, claim, truncation=False):
            return {"input_ids": list(range(8))}

        def judge(self, context, claim):
            self.contexts.append(context)
            return 0.8

    model = RecordingModel()
    session = {"id": "joint", "current_revision": "r1", "events": [
        {"id": "a", "kind": "tool", "revision": "r1", "output": "First run failed.",
         "result": {"type": "test", "test": "case", "status": "passed", "exit_code": 1}},
        {"id": "b", "kind": "tool", "revision": "r1", "output": "Second run passed."},
    ], "checks": {"conflict": {"type": "test_result", "test": "case"}},
    "handoff": {"text": "", "findings": [
        {"id": "free", "claim": "The retries show a change.", "evidence_ids": ["b", "a"]},
        {"id": "conflict", "claim": "The case passed.", "evidence_ids": ["a"]},
    ]}}
    results = HandoffVerifier(model).verify(session)["findings"]
    assert results[0]["verdict"] == "supported"
    assert "First run failed." in model.contexts[0]
    assert "Second run passed." in model.contexts[0]
    assert model.contexts[0].index("First run") < model.contexts[0].index("Second run")
    assert results[1]["verdict"] == "insufficient_evidence"


def test_decision_provenance_records_rule_and_neural_evidence():
    class Scorer:
        max_length = 32

        @staticmethod
        def tokenizer(context, claim, truncation=False):
            return {"input_ids": list(range(5))}

        def judge(self, context, claim):
            assert context == "The check passed."
            return 0.7

    session = {"id": "provenance", "current_revision": "r1", "events": [
        {"id": "run", "kind": "tool", "revision": "r1", "output": "The check passed.",
         "result": {"type": "test", "test": "case", "status": "passed", "exit_code": 0}},
    ], "checks": {"structured": {"type": "test_result", "test": "case"}},
    "handoff": {"text": "", "findings": [
        {"id": "structured", "claim": "The case passed.", "evidence_ids": ["run"]},
        {"id": "free", "claim": "The check passed.", "evidence_ids": ["run"]},
    ]}}
    rule, neural = HandoffVerifier(Scorer(), 0.5).verify(session)["findings"]
    assert rule["decision_component"] == "rules"
    assert rule["rule_verdict"] == "supported"
    assert rule["neural_fallback_reached"] is False
    assert rule["cape_probability"] is None
    assert neural["decision_component"] == "cape"
    assert neural["rule_verdict"] is None
    assert neural["neural_fallback_reached"] is True
    assert neural["neural_fallback_scored"] is True
    assert neural["cape_probability"] == 0.7
    assert neural["model_passages"] == [{"event_id": "run", "line": 1, "text": "The check passed."}]
