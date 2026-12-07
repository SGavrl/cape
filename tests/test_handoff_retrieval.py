import json
from pathlib import Path

from cape.handoff import HandoffVerifier, render_handoff_compact
from cape.handoff_retrieval import command_passages, rank_evidence, shortlist_passages
from scripts.verify_handoff import inspect_event


def result_metrics(passages, decisive):
    """Local test helper for citation coverage; no benchmark data required."""
    found = []
    for reference in decisive:
        event_id, line_text = reference.rsplit(":", 1)
        line = int(line_text)
        found.append(any(passage["event_id"] == event_id and
                         passage["first_line"] <= line <= passage["last_line"]
                         for passage in passages))
    return {"any_decisive": any(found), "all_decisive": all(found)}


def session():
    return {
        "id": "resume/test", "events": [
            {"id": "step-1", "kind": "tool", "command": "python run_checks.py",
             "command_source": "recorder", "output": "Ran 0 tests\n\nOK\nSummary repeated elsewhere"},
            {"id": "step-2", "kind": "tool", "command": "python run_checks.py",
             "command_source": "recorder", "output": "Ran 2 tests\n\nFAILED (errors=1)"},
            {"id": "summary", "kind": "assistant", "output": "All tests passed"},
        ],
        "checks": {}, "handoff": {"text": "The tests passed.", "findings": [
            {"id": "f1", "claim": "The test suite passed.", "evidence_ids": ["step-1"]},
        ]},
    }


def test_windows_keep_command_and_original_line_numbers():
    source = session()
    windows = command_passages(source)
    assert [(p["event_id"], p["first_line"], p["last_line"]) for p in windows] == [
        ("step-1", 1, 3), ("step-1", 4, 4), ("step-2", 1, 3),
    ]
    assert "3: OK" in windows[0]["context"]
    assert "command (recorder): python run_checks.py" in windows[0]["context"]
    assert "FAILED (errors=1)" in windows[2]["surrounding_output"]
    assert "summary" not in [p["event_id"] for p in windows]


def test_retrieval_never_promotes_verdict_and_returns_citable_passages():
    source = session()
    before = HandoffVerifier(evidence_mode="operation_aware").verify(source)
    ranked = rank_evidence(source, "The test suite passed.", ranker="bm25")
    after = HandoffVerifier(evidence_mode="operation_aware").verify(source)
    assert before == after
    assert before["findings"][0]["verdict"] == "insufficient_evidence"
    assert len(ranked["passages"]) <= 3
    assert all(p["event_id"] in {"step-1", "step-2"} for p in ranked["passages"])
    assert "[open] The test suite passed." in render_handoff_compact(before, {"f1": ranked})
    assert "Command (recorder): python run_checks.py" in inspect_event(source, "step-1")


def test_shortlist_and_decisive_metrics_are_stable():
    source = session()
    windows = command_passages(source)
    selected, total = shortlist_passages("tests passed", windows)
    assert total == 3
    assert selected == windows
    metrics = result_metrics([windows[0]], ["step-1:1", "step-1:3"])
    assert metrics["all_decisive"] and metrics["any_decisive"]
    assert result_metrics([windows[2]], ["step-1:3"])["any_decisive"] is False


def test_cape_ranks_same_candidate_context_without_changing_claim():
    class FakeTokenizer:
        def __call__(self, context, claim, **kwargs):
            return {"input_ids": [0] * (len(context.split()) + len(claim.split()))}

    class FakeCape:
        tokenizer = FakeTokenizer()
        max_length = 256

        def judge_pairs(self, contexts, claims, *, batch_size):
            assert all(claim == "The test suite passed." for claim in claims)
            return [0.9 if "FAILED" in context else 0.1 for context in contexts]

    source = session()
    ranked = rank_evidence(source, "The test suite passed.", ranker="cape", model=FakeCape())
    assert ranked["passages"][0]["event_id"] == "step-2"
    assert ranked["passages"][0]["score"] == 0.9
    assert ranked["passages"][0]["command"] == "python run_checks.py"


def test_shortlist_rerank_preserves_citations_and_stable_ties():
    class FakeTokenizer:
        def __call__(self, context, claim, **kwargs):
            return {"input_ids": [0] * (len(context.split()) + len(claim.split()))}

    class FakeCape:
        tokenizer = FakeTokenizer()
        max_length = 256

        def judge_pairs(self, contexts, claims, *, batch_size, sort_by_length=False):
            assert len(contexts) == len(claims) == 3
            assert sort_by_length
            return [0.50000001, 0.50000001, 0.5]

    source = session()
    ranked = rank_evidence(source, "The test suite passed.", ranker="cape",
                           model=FakeCape(), rerank_depth=3, sort_by_length=True,
                           include_candidate_scores=True)
    assert [(p["event_id"], p["first_line"]) for p in ranked["passages"]] == [
        ("step-1", 1), ("step-1", 4), ("step-2", 1)]
    assert ranked["candidate_windows"] == 3
    assert ranked["rerank_depth"] == 3
    assert ranked["candidate_scores"] == [0.50000001, 0.50000001, 0.5]


def test_explicit_runs_prioritize_their_result_lines_without_upgrading_verdict():
    source = session()
    ranked = rank_evidence(source, "The first run failed and a later run passed.",
                           ranker="bm25", top_k=3,
                           evidence_ids=["step-1", "step-2"])
    assert [(p["event_id"], p["selection"]) for p in ranked["passages"][:2]] == [
        ("step-1", "explicit"), ("step-2", "explicit")]
    assert any(line["text"] == "OK" for line in ranked["passages"][0]["lines"])
    assert any("FAILED" in line["text"] for line in ranked["passages"][1]["lines"])


def test_pseudo_citation_points_into_full_source_event():
    source = session()
    source["events"].append({"id": "citation", "kind": "tool", "source_event_id": "step-1",
                             "source_line": 3, "command": "python run_checks.py", "output": "OK"})
    ranked = rank_evidence(source, "The test suite passed.",
                           evidence_ids=["citation"])
    assert ranked["passages"][0]["event_id"] == "step-1"
    assert ranked["passages"][0]["first_line"] <= 3 <= ranked["passages"][0]["last_line"]
    assert ranked["passages"][0]["selection"] == "explicit"


def test_excerpt_only_session_marks_missing_full_output():
    source = session()
    source["events"] = [{"id": "citation", "kind": "tool", "source_event_id": "step-9",
                         "source_line": 27, "command": "pytest -q", "output": "FAILED (errors=1)"}]
    passages = command_passages(source)
    assert len(passages) == 1
    assert passages[0]["event_id"] == "step-9"
    assert passages[0]["first_line"] == 27
    assert passages[0]["source_excerpt_only"] is True
    assert "full source event unavailable" in passages[0]["context"]


def test_compact_view_keeps_disputed_claim_and_full_citation():
    source = session()
    report = HandoffVerifier(evidence_mode="operation_aware").verify(source)
    rendered = render_handoff_compact(report)
    assert "Original handoff: The tests passed." in rendered
    assert "Directly observed: step-1:3 OK" in rendered
    assert "Inspect: step-1 command (recorder): python run_checks.py" in rendered
    assert len(rendered.splitlines()) <= 10


def test_public_resume_examples_fit_one_screen_and_keep_every_finding():
    root = Path(__file__).resolve().parents[1]
    for name in ("handoff_sympy_resume.json", "handoff_logscale_resume.json"):
        source = json.loads((root / "examples" / name).read_text())
        report = HandoffVerifier(evidence_mode="operation_aware").verify(source)
        rendered = render_handoff_compact(report)
        assert len(rendered.splitlines()) <= 24, name
        for finding in source["handoff"]["findings"]:
            assert finding["claim"] in rendered
    sympy = json.loads((root / "examples/handoff_sympy_resume.json").read_text())
    text = render_handoff_compact(HandoffVerifier(evidence_mode="operation_aware").verify(sympy))
    assert "step-35:15 All tests passed successfully." in text
    assert "step-35 command (recorder): python test_permutation.py" in text
    logscale = json.loads((root / "examples/handoff_logscale_resume.json").read_text())
    logscale_text = render_handoff_compact(HandoffVerifier(evidence_mode="operation_aware").verify(logscale))
    assert 'step-12:1 Found 1 matches for "class LogScale"' in logscale_text
