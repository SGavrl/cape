"""A small real test for the recorded handoff quickstart."""

import json
from pathlib import Path

from cape.handoff import HandoffVerifier
from cape.operation import operation_metadata


def test_selected_operation():
    event = {
        "id": "example",
        "command": "python -m pytest -q tests/test_release_example.py::test_selected_operation",
        "command_source": "recorder",
    }
    metadata = operation_metadata(event)
    assert metadata["operation"] == "pytest"
    assert metadata["scope"] == "targeted_test"
    assert metadata["test_selection"] == "tests/test_release_example.py::test_selected_operation"


def test_recorded_result_preserves_scope():
    session = json.loads((Path(__file__).parents[1] /
                          "examples/recorded_test_session.json").read_text())
    report = HandoffVerifier(evidence_mode="operation_aware").verify(session)
    assert [(item["id"], item["verdict"]) for item in report["findings"]] == [
        ("selected", "supported"), ("suite", "insufficient_evidence")]


def test_skipped_result_is_not_a_pass():
    session = json.loads((Path(__file__).parents[1] /
                          "examples/recorded_test_session.json").read_text())
    session["events"][0]["output"] = "1 skipped in 0.01s\n"
    session["events"][0]["result"]["status"] = "skipped"
    result = HandoffVerifier(evidence_mode="operation_aware").verify(session)
    assert result["findings"][0]["verdict"] == "contradicted"


def test_result_from_other_revision_does_not_count():
    session = json.loads((Path(__file__).parents[1] /
                          "examples/recorded_test_session.json").read_text())
    session["checks"]["selected"]["revision"] = "another-revision"
    result = HandoffVerifier(evidence_mode="operation_aware").verify(session)
    assert result["findings"][0]["verdict"] == "insufficient_evidence"
