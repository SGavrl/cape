"""Replay coding-agent handoffs against original tool evidence."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .operation import operation_header, operation_metadata


WORD = re.compile(r"[a-z0-9_]+")


def _terms(value):
    return set(WORD.findall(value.lower()))


@dataclass
class HandoffVerifier:
    model: object | None = None
    threshold: float = 0.53
    max_passages: int = 8
    evidence_mode: str = "output_only"

    def __post_init__(self):
        if self.evidence_mode not in {"output_only", "operation_aware"}:
            raise ValueError("evidence_mode must be output_only or operation_aware")

    def _passages(self, session, finding):
        events = session["events"]
        by_id = {event["id"]: event for event in events}
        position = {event["id"]: index for index, event in enumerate(events)}
        refs = finding.get("evidence_ids")
        missing = [ref for ref in refs or [] if ref not in by_id]
        if refs is not None:
            selected = [by_id[ref] for ref in refs if ref in by_id]
            selection = "explicit"
        else:
            candidates = [event for event in events if event.get("kind") == "tool"]
            selected = sorted(
                candidates,
                key=lambda event: (
                    -len(_terms(finding["claim"]) & _terms(event.get("output", ""))),
                    position[event["id"]],
                ),
            )[: self.max_passages]
            selection = "retrieved"
        selected = sorted(
            (event for event in selected if event.get("kind") == "tool"),
            key=lambda event: position[event["id"]],
        )
        passages = []
        for event in selected:
            for number, line in enumerate(event.get("output", "").splitlines(), 1):
                if line.strip():
                    passage = {"event_id": event["id"], "line": number, "text": line}
                    if self.evidence_mode == "operation_aware":
                        passage["operation_metadata"] = operation_metadata(event)
                    passages.append(passage)
        return selected, passages, selection, missing

    def _structured(self, session, finding, selected):
        spec = session.get("checks", {}).get(finding["id"], {})
        kind = spec.get("type")
        if kind == "operation_result":
            if session.get("checks_source") not in {"recorder", "evaluator"}:
                return "insufficient_evidence", "The operation check is not trusted."
            expected_operation = spec.get("operation")
            expected_scope = spec.get("scope")
            expected_selection = spec.get("test_selection")
            expected_status = spec.get("expected_status")
            revision = spec.get("revision")
            if not expected_operation or not expected_status:
                return "insufficient_evidence", "The operation check lacks operation or status."
            candidates = []
            for event in selected:
                if event.get("command_source") != "recorder" or event.get("result_source") != "recorder":
                    continue
                meta = operation_metadata(event)
                if (meta["operation"] != expected_operation
                    or (expected_scope is not None and meta["scope"] != expected_scope)
                    or (expected_selection is not None and meta["test_selection"] != expected_selection)
                    or (revision is not None and (meta["revision"] == "unavailable" or meta["revision"] != revision))):
                    continue
                candidates.append(event)
            if not candidates:
                return "insufficient_evidence", "No recorder-verified operation covers the claimed scope and revision."
            latest = candidates[-1]
            result = latest.get("result", {})
            status = result.get("status")
            exit_code = latest.get("exit_code", result.get("exit_code"))
            if status not in {"passed", "failed", "skipped"} or exit_code is None:
                return "insufficient_evidence", "The matching operation lacks a completed recorded result."
            if (status == "passed" and exit_code != 0) or (status == "failed" and exit_code == 0):
                return "insufficient_evidence", "Recorded status conflicts with exit status."
            if status == expected_status:
                return "supported", "A recorder-verified operation passed at the claimed scope and revision."
            return "contradicted", f"The matching operation was {status}, rather than {expected_status}."
        if kind == "test_result":
            if not spec.get("test") or spec.get("expected_status", "passed") not in {"passed", "failed", "skipped"}:
                return "insufficient_evidence", "The recorder check is incomplete."
            current = spec.get("revision", session.get("current_revision"))
            if current is None:
                return "insufficient_evidence", "The test revision was not recorded."
            matches = [event for event in selected if event.get("result", {}).get("test") == spec.get("test")]
            matches = [event for event in matches if event.get("revision") == current]
            required_settings = spec.get("settings", {})
            matches = [event for event in matches if all(
                event.get("result", {}).get("settings", {}).get(key) == value
                for key, value in required_settings.items()
            )]
            if not matches:
                return "insufficient_evidence", "No test result on the specified revision."
            latest = matches[-1]["result"]
            status = latest.get("status")
            expected = spec.get("expected_status", "passed")
            exit_code = latest.get("exit_code")
            if exit_code is not None and (
                (status == "passed" and exit_code != 0)
                or (status == "skipped" and exit_code != 0)
                or (status == "failed" and exit_code == 0)
            ):
                return "insufficient_evidence", "Structured status conflicts with the exit code."
            if status == expected:
                return "supported", f"The test was {status} on the specified revision."
            if status in {"passed", "failed", "skipped"}:
                return "contradicted", f"The test was {status}, rather than {expected}, on the specified revision."
            return "insufficient_evidence", "The test has no completed result."
        if kind == "suite_result":
            expected = set(spec.get("expected_tests", []))
            if not expected:
                return "insufficient_evidence", "No expected tests were recorded."
            current = session.get("current_revision")
            if current is None:
                return "insufficient_evidence", "The suite revision was not recorded."
            latest = {}
            for event in selected:
                result = event.get("result", {})
                if event.get("revision") == current and result.get("type") == "test":
                    status = result.get("status")
                    exit_code = result.get("exit_code")
                    latest[result.get("test")] = (
                        "unknown" if exit_code is not None and (
                            (status in {"passed", "skipped"} and exit_code != 0)
                            or (status == "failed" and exit_code == 0)
                        ) else status
                    )
            missing = expected - set(latest)
            if missing:
                return "insufficient_evidence", f"Tests have no result: {', '.join(sorted(missing))}."
            if any(latest[name] == "unknown" for name in expected):
                return "insufficient_evidence", "A structured status conflicts with its exit code."
            if any(latest[name] != "passed" for name in expected):
                return "contradicted", "At least one required test did not pass."
            return "supported", "All required tests passed on the specified revision."
        if kind == "intervention":
            variable = spec.get("variable")
            before = spec.get("before")
            after = spec.get("after")
            if not variable or before is None or after is None or before == after:
                return "insufficient_evidence", "The comparison setting is incomplete."
            runs = [event for event in selected if event.get("result", {}).get("type") == "run"]
            pairs = []
            for index, first in enumerate(runs):
                for second in runs[index + 1:]:
                    a, b = first["result"], second["result"]
                    if a.get("settings", {}).get(variable) != before or b.get("settings", {}).get(variable) != after:
                        continue
                    if first.get("revision") is None or a.get("reproducer") is None or a.get("input") is None:
                        continue
                    if first.get("revision") != second.get("revision"):
                        continue
                    if a.get("reproducer") != b.get("reproducer") or a.get("input") != b.get("input"):
                        continue
                    other = set(a.get("settings", {})) | set(b.get("settings", {}))
                    if any(a.get("settings", {}).get(key) != b.get("settings", {}).get(key) for key in other if key != variable):
                        continue
                    pairs.append((first, second))
            if any(a["result"].get("status") == "failed" and b["result"].get("status") == "passed" for a, b in pairs):
                return "supported", "A controlled failed-to-passed comparison changes only the named setting."
            if pairs and all(b["result"].get("status") == "failed" for _, b in pairs):
                return "contradicted", "Controlled runs with the changed setting failed."
            return "open_hypothesis", "The recorded runs do not isolate the named setting."
        return None, None

    def _model_score(self, claim, passages, selected, *, score=True):
        if self.evidence_mode == "output_only":
            context = "\n".join(p["text"] for p in passages)
            if self.model is None or not passages:
                return None, False, context, None, [], passages
            count = len(self.model.tokenizer(context, claim, truncation=False)["input_ids"])
            if count > self.model.max_length:
                return None, True, context, count, [], passages
            probability = self.model.judge(context, claim) if score else None
            return probability, False, context, count, [], passages

        event_by_id = {event["id"]: event for event in selected}
        groups = {event.get("source_event_id", event["id"]): {"event": event, "passages": []}
                  for event in selected}
        passage_group = {}
        for passage in passages:
            event = event_by_id[passage["event_id"]]
            source_id = event.get("source_event_id", event["id"])
            groups[source_id]["passages"].append(passage)
            passage_group[id(passage)] = source_id
        included = {source_id: [] for source_id in groups}
        full_commands = False

        def context_text():
            chunks = []
            for source_id, group in groups.items():
                chunk = operation_header(group["event"], include_body=full_commands)
                lines = included[source_id]
                if lines:
                    chunk += "\n" + "\n".join(
                        f"{p.get('operation_metadata', {}).get('source_line') or p['line']}: {p['text']}"
                        for p in lines)
                chunks.append(chunk)
            return "\n\n".join(chunks)

        context = context_text()
        if self.model is None:
            return None, False, context, None, [], passages
        tokenizer = self.model.tokenizer

        def tokens():
            return len(tokenizer(context_text(), claim, truncation=False)["input_ids"])

        count = tokens()
        if count > self.model.max_length:
            return None, True, context, count, passages, []

        # A multiline command can contain the code that establishes the claim.
        # Reserve room for it before selecting output. If it cannot fit, abstain.
        if any(operation_metadata(group["event"]).get("omitted_command_body")
               for group in groups.values()):
            full_commands = True
            full_count = tokens()
            if full_count > self.model.max_length:
                full_commands = False
                return None, True, context, count, passages, []

        claim_terms = _terms(claim)
        status = re.compile(r"\b(?:passed|failed|skipped|deselected|collected|error|traceback|timed out)\b", re.I)
        required = []
        for group in groups.values():
            lines = group["passages"]
            ranked = sorted(lines, key=lambda p: (
                -len(claim_terms & _terms(p["text"])), -int(bool(status.search(p["text"]))), p["line"]))
            if ranked:
                required.append(ranked[0])
            status_lines = [p for p in ranked if status.search(p["text"])]
            if status_lines and status_lines[0] not in required:
                required.append(status_lines[0])

        def add_line(passage):
            group = included[passage_group[id(passage)]]
            group.append(passage)
            group.sort(key=lambda p: p["line"])
            if tokens() > self.model.max_length:
                group.remove(passage)
                return False
            return True

        for passage in required:
            if not add_line(passage):
                used = {id(p) for group in included.values() for p in group}
                omitted = [p for p in passages if id(p) not in used]
                context = context_text()
                return None, True, context, tokens(), omitted, [p for group in included.values() for p in group]
        optional = [p for p in passages if p not in required]
        optional.sort(key=lambda p: (-len(claim_terms & _terms(p["text"])),
                                     -int(bool(status.search(p["text"]))), p["event_id"], p["line"]))
        for passage in optional:
            add_line(passage)
        used = {id(p) for group in included.values() for p in group}
        omitted = [p for p in passages if id(p) not in used]
        context = context_text()
        count = tokens()
        probability = self.model.judge(context, claim) if score and passages else None
        used_passages = [p for p in passages if id(p) in used]
        return probability, False, context, count, omitted, used_passages

    def verify(self, session):
        ids = [event["id"] for event in session["events"]]
        if len(ids) != len(set(ids)):
            raise ValueError("event IDs must be unique")
        # Several selected lines may point back to one tool call. They may
        # share a header only when the recorded operation really is the same.
        sources = {}
        for event in session["events"]:
            source_id = event.get("source_event_id", event["id"])
            identity = (event.get("command"), event.get("command_source"),
                        event.get("exit_code"), event.get("revision"),
                        event.get("revision_kind"), event.get("result_source"),
                        repr(event.get("result")))
            if source_id in sources and sources[source_id] != identity:
                raise ValueError(f"source event {source_id} links conflicting operations")
            sources[source_id] = identity
        findings = []
        for finding in session["handoff"]["findings"]:
            selected, passages, selection, missing = self._passages(session, finding)
            superseded = [event["id"] for event in selected if event.get("superseded_by")]
            active = [event for event in selected if not event.get("superseded_by")]
            active_passages = [p for p in passages if p["event_id"] not in superseded]
            rule_verdict = None
            fallback_reached = False
            decision_component = "evidence_guard"
            if missing:
                verdict, reason = "insufficient_evidence", "Referenced evidence is missing."
                score, truncated, model_context, pair_tokens, omitted, used_passages = None, False, "", None, [], []
            else:
                verdict, reason = self._structured(session, finding, active)
                rule_verdict = verdict
                fallback_reached = verdict is None
                score, truncated, model_context, pair_tokens, omitted, used_passages = self._model_score(
                    finding["claim"], active_passages, active, score=verdict is None,
                )
                if verdict is None:
                    if truncated:
                        verdict = "insufficient_evidence"
                        reason = ("Recorded command or essential output cannot fit the checkpoint input budget."
                                  if self.evidence_mode == "operation_aware" else
                                  "Joint evidence exceeds the checkpoint input budget.")
                    elif score is None:
                        verdict = "insufficient_evidence"
                        reason = ("Cited tool output is available; no neural judgment was requested."
                                  if active_passages else "No independent tool evidence is available.")
                    else:
                        verdict = "supported" if score >= self.threshold else "insufficient_evidence"
                        reason = "Joint evidence scored by CAPE."
                        decision_component = "cape"
                else:
                    decision_component = "rules"
                if superseded and verdict != "supported":
                    reason += " Earlier evidence was superseded."
            omitted_commands = []
            if self.evidence_mode == "operation_aware":
                for event in active if not missing else []:
                    meta = operation_metadata(event)
                    body = meta.get("omitted_command_body", "")
                    if body and body not in model_context:
                        omitted_commands.append({"event_id": event["id"], "body": body})
            findings.append({
                "id": finding["id"], "claim": finding["claim"], "verdict": verdict,
                "reason": reason, "source_event_ids": [event["id"] for event in selected],
                "passages": passages, "evidence_selection": selection,
                "selected_operations": [operation_metadata(event) for event in selected]
                                       if self.evidence_mode == "operation_aware" else [],
                "missing_evidence_ids": missing, "truncated": truncated,
                "superseded_evidence_ids": superseded,
                "cape_probability": score,
                "model_score": score,
                "score_kind": "calibrated_probability",
                "rule_verdict": rule_verdict,
                "decision_component": decision_component,
                "neural_fallback_reached": fallback_reached,
                "neural_fallback_scored": fallback_reached and score is not None,
                "model_passages": active_passages if fallback_reached else [],
                "actual_model_passages": used_passages if fallback_reached else [],
                "model_context": model_context,
                "pair_token_count": pair_tokens,
                "max_pair_tokens": self.model.max_length if self.model is not None else None,
                "omitted_passages": omitted,
                "omitted_commands": omitted_commands,
                "evidence_mode": self.evidence_mode,
            })
        return {"session_id": session["id"], "original_handoff": session["handoff"], "findings": findings}


def render_handoff(report):
    lines = ["Original handoff:", report["original_handoff"].get("text", ""), "", "Verified findings:"]
    for item in report["findings"]:
        lines.append(f"- [{item['verdict']}] {item['claim']}")
        lines.append(f"  {item['reason']}")
        if item["evidence_selection"] == "retrieved":
            lines.append("  Evidence references were retrieved from tool events.")
        if item["missing_evidence_ids"]:
            lines.append(f"  Missing event IDs: {', '.join(item['missing_evidence_ids'])}")
        if item["superseded_evidence_ids"]:
            lines.append(f"  Superseded event IDs: {', '.join(item['superseded_evidence_ids'])}")
        if item["truncated"]:
            lines.append("  Selected passages exceed the CAPE checkpoint input budget.")
        if item.get("pair_token_count") is not None:
            lines.append(f"  CAPE input: {item['pair_token_count']}/{item['max_pair_tokens']} tokens.")
        seen_operations = set()
        for metadata in item.get("selected_operations", []):
            source_id = metadata["source_event_id"]
            if source_id in seen_operations:
                continue
            seen_operations.add(source_id)
            lines.append(f"  {source_id} command ({metadata['command_source']}): {metadata['command']}")
            lines.append(f"    operation={metadata['operation']} scope={metadata['scope']} "
                         f"test_selection={metadata['test_selection']} exit_status={metadata['exit_status']} "
                         f"revision({metadata['revision_kind']})={metadata['revision']}")
        omitted_keys = {(p["event_id"], p["line"]) for p in item.get("omitted_passages", [])}
        for passage in item["passages"]:
            metadata = passage.get("operation_metadata")
            if metadata and metadata["source_event_id"] not in seen_operations:
                seen_operations.add(metadata["source_event_id"])
                lines.append(
                    f"  {passage['event_id']} command ({metadata['command_source']}): {metadata['command']}")
                lines.append(
                    f"    operation={metadata['operation']} scope={metadata['scope']} "
                    f"test_selection={metadata['test_selection']} "
                    f"exit_status={metadata['exit_status']} "
                    f"revision({metadata['revision_kind']})={metadata['revision']}")
            prefix = "OMITTED from CAPE " if (passage["event_id"], passage["line"]) in omitted_keys else ""
            lines.append(f"  {prefix}{passage['event_id']}:{passage['line']}: {passage['text']}")
        for command in item.get("omitted_commands", []):
            lines.append(f"  OMITTED command body for {command['event_id']}: {command['body']}")
    return "\n".join(lines)


def render_handoff_compact(report, retrieval=None):
    """One-screen resume view; the full report retains every original line."""
    import textwrap

    original = " ".join(report["original_handoff"].get("text", "").split())
    shown = textwrap.shorten(original, width=140, placeholder="…")
    lines = [f"Session: {report['session_id']}", f"Original handoff: {shown}"]
    if shown != original:
        lines.append("  Full original text and every citation: --full or --json")
    lines.append(f"Findings ({len(report['findings'])}):")
    for item in report["findings"]:
        label = "open" if item["verdict"] in {"insufficient_evidence", "open_hypothesis"} else item["verdict"]
        lines.append(f"- [{label}] {item['claim']}")
        if item["verdict"] == "supported":
            continue
        if item.get("missing_evidence_ids"):
            lines.append("  Missing: " + ", ".join(item["missing_evidence_ids"]))
        passages = [p for p in item["passages"] if p["text"].strip()]
        if passages:
            claim_terms = _terms(item["claim"])
            boilerplate = re.compile(r"deprecationwarning|end of matches|^observation:|^root@|^\[command finished", re.I)
            def relevance(p):
                return (
                -int(bool(boilerplate.search(p["text"]))),
                int(bool(re.search(r"\b(?:passed|failed|ok|error)\b", p["text"], re.I))),
                len(claim_terms & _terms(p["text"])),
                -len(p["text"]), -p["line"],
                )
            chosen = []
            seen_text = set()
            for passage in sorted(passages, key=relevance, reverse=True):
                if passage["text"] in seen_text or boilerplate.search(passage["text"]):
                    continue
                if chosen and not ("both" in claim_terms or ("from" in claim_terms and "to" in claim_terms)):
                    break
                if chosen and not (claim_terms & _terms(passage["text"])):
                    break
                chosen.append(passage)
                seen_text.add(passage["text"])
                if len(chosen) == 2:
                    break
            if not chosen:
                chosen = [max(passages, key=relevance)]
            seen_operations = set()
            for passage in chosen:
                excerpt = textwrap.shorten(passage["text"].strip(), width=115, placeholder="…")
                metadata = passage.get("operation_metadata") or next(
                    (m for m in item.get("selected_operations", []) if m["source_event_id"] == passage["event_id"]), None)
                citation_event = metadata["source_event_id"] if metadata else passage["event_id"]
                citation_line = metadata.get("source_line") if metadata else None
                lines.append(f"  Directly observed: {citation_event}:{citation_line or passage['line']} {excerpt}")
                if metadata and metadata["source_event_id"] not in seen_operations:
                    seen_operations.add(metadata["source_event_id"])
                    command = textwrap.shorten(metadata["command_preview"], width=95, placeholder="…")
                    lines.append(f"  Inspect: {metadata['source_event_id']} command ({metadata['command_source']}): {command}")
        else:
            lines.append(f"  {item['reason']}")
        if item.get("truncated"):
            lines.append("  CAPE input budget exceeded; omitted lines are in --full.")
        if retrieval and item["id"] in retrieval and item["evidence_selection"] == "retrieved":
            ranked = retrieval[item["id"]]["passages"]
            citations = [f"{p['event_id']}:{p['first_line']}-{p['last_line']}" for p in ranked]
            lines.append("  Related passages (" + retrieval[item["id"]]["ranker"] + "): "
                         + (", ".join(citations) if citations else "none"))
    return "\n".join(lines)
