"""Operation provenance, scope, and input-budget regressions."""
import json
from pathlib import Path

from cape.handoff import HandoffVerifier, render_handoff
from cape.operation import operation_metadata


class Model:
    max_length = 256

    def __init__(self, score=0.9):
        self.score = score
        self.seen = []

    @staticmethod
    def tokenizer(context, claim, truncation=False):
        return {"input_ids": list(range(len((context + claim).split()) + 3))}

    def judge(self, context, claim):
        self.seen.append((context, claim))
        return self.score


def session(command, output, claim, *, result=None, check=None, extra=None):
    event = {"id": "run", "kind": "tool", "command": command, "command_source": "recorder",
             "output": output, "result_source": "recorder", "result": result or {}}
    event.update(extra or {})
    return {"id": "operation", "events": [event],
            "checks_source": "evaluator", "checks": {"f": check} if check else {},
            "handoff": {"text": claim, "findings": [
                {"id": "f", "claim": claim, "evidence_ids": ["run"]}]}}


def test_reported_command_does_not_become_recorder_metadata():
    event = {"id": "e", "kind": "tool", "command": "pytest -q", "output": "1 passed",
             "exit_code": 0, "revision": "abc"}
    metadata = operation_metadata(event)
    assert metadata["command_source"] == "reported"
    assert metadata["operation"] == "unavailable"
    assert metadata["exit_status"] == "unavailable"
    assert metadata["revision"] == "unavailable"


def test_shell_prefix_and_targeted_scope_are_parsed():
    event = {"id": "e", "kind": "tool", "command_source": "recorder",
             "command": "cd /repo && PYTHONPATH=. python manage.py test test_inlines",
             "result": {"exit_code": 0}}
    metadata = operation_metadata(event)
    assert (metadata["operation"], metadata["scope"], metadata["test_selection"]) == (
        "django_test", "targeted_test", "test_inlines")
    assert operation_metadata({"id": "p", "command_source": "recorder",
                               "command": "python -m pytest -q"})["scope"] == "suite"


def test_operation_and_output_are_linked_and_shown():
    model = Model()
    payload = session("python test_case.py", "one result passed", "The case passed.",
                      extra={"exit_code": 0, "revision": "abc", "revision_kind": "recorded_commit"})
    item = HandoffVerifier(model, 0.5, evidence_mode="operation_aware").verify(payload)["findings"][0]
    assert item["verdict"] == "supported"
    assert "command (recorder): python test_case.py" in item["model_context"]
    assert "one result passed" in item["model_context"]
    assert item["selected_operations"][0]["exit_status"] == 0
    assert "revision (recorded_commit): abc" in item["model_context"]
    assert "test_selection=unavailable" in render_handoff(
        {"original_handoff": payload["handoff"], "findings": [item]})


def test_scope_and_status_checks_do_not_promote_wrong_operation():
    payload = session("python test_permutation.py", "All tests passed successfully.",
                      "The pytest suite passed.",
                      result={"status": "passed", "exit_code": 0},
                      check={"type": "operation_result", "operation": "pytest",
                             "scope": "suite", "expected_status": "passed"},
                      extra={"exit_code": 0})
    result = HandoffVerifier(Model(), evidence_mode="operation_aware").verify(payload)["findings"][0]
    assert result["verdict"] == "insufficient_evidence"
    assert result["decision_component"] == "rules"
    payload["events"][0]["command"] = "pytest -q test_permutation.py"
    payload["checks"]["f"]["scope"] = "suite"
    assert HandoffVerifier(Model(), evidence_mode="operation_aware").verify(payload)["findings"][0]["verdict"] == "insufficient_evidence"
    payload["checks"]["f"]["scope"] = "targeted_test"
    payload["checks"]["f"]["test_selection"] = "test_permutation.py"
    assert HandoffVerifier(Model(), evidence_mode="operation_aware").verify(payload)["findings"][0]["verdict"] == "supported"


def test_skipped_and_wrong_revision_do_not_count_as_passed():
    payload = session("pytest -q", "1 skipped", "All tests passed.",
                      result={"status": "skipped", "exit_code": 0},
                      check={"type": "operation_result", "operation": "pytest",
                             "scope": "suite", "expected_status": "passed"},
                      extra={"exit_code": 0, "revision": "old", "revision_kind": "recorded_commit"})
    verifier = HandoffVerifier(Model(), evidence_mode="operation_aware")
    assert verifier.verify(payload)["findings"][0]["verdict"] == "contradicted"
    payload["checks"]["f"]["revision"] = "new"
    assert verifier.verify(payload)["findings"][0]["verdict"] == "insufficient_evidence"
    payload["events"][0].pop("revision")
    assert verifier.verify(payload)["findings"][0]["verdict"] == "insufficient_evidence"


def test_long_command_abstains_and_shows_omission():
    model = Model()
    command = "python - <<'PY'\n" + "print('important evidence')\n" * 500 + "PY"
    payload = session(command, "important evidence", "The script printed important evidence.")
    result = HandoffVerifier(model, evidence_mode="operation_aware").verify(payload)["findings"][0]
    assert result["verdict"] == "insufficient_evidence"
    assert result["truncated"]
    assert result["omitted_commands"]
    assert not model.seen
    assert "OMITTED command body" in render_handoff(
        {"original_handoff": payload["handoff"], "findings": [result]})


def test_source_lines_cannot_join_different_commands():
    payload = session("pytest -q first.py", "1 passed", "The tests passed.")
    payload["events"][0]["source_event_id"] = "same-tool-call"
    second = dict(payload["events"][0], id="other", command="pytest -q second.py")
    payload["events"].append(second)
    try:
        HandoffVerifier(Model(), evidence_mode="operation_aware").verify(payload)
    except ValueError as error:
        assert "conflicting operations" in str(error)
    else:
        raise AssertionError("different commands were merged into one source event")
