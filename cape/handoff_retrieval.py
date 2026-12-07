"""Find short, command-linked passages for unresolved handoff claims.

Retrieval supplies citations only. It never changes a verifier verdict.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from .operation import operation_metadata


WORDS = re.compile(r"[a-z0-9_]+")
STATUS = re.compile(r"\b(?:ok|passed|failed|error|traceback|skipped|exit code|ran \d+ tests|incorrectly)\b", re.I)


def _words(text):
    return WORDS.findall(text.lower())


def _bm25(query, documents):
    """Score a fixed candidate list; indices remain in source order on ties."""
    if not documents:
        return []
    terms = [_words(document) for document in documents]
    query_terms = set(_words(query))
    lengths = [len(items) for items in terms]
    mean_length = sum(lengths) / len(lengths) or 1
    frequencies = [Counter(items) for items in terms]
    document_frequency = Counter(word for counts in frequencies for word in counts)
    size = len(documents)
    scores = []
    for counts, length in zip(frequencies, lengths):
        score = 0.0
        for word in query_terms:
            tf = counts[word]
            if tf:
                df = document_frequency[word]
                idf = math.log1p((size - df + 0.5) / (df + 0.5))
                score += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * length / mean_length))
        scores.append(score)
    return scores


def command_passages(session, *, window_lines=3):
    """Split outputs at original command boundaries, retaining source lines."""
    if window_lines < 1:
        raise ValueError("window_lines must be positive")
    candidates = []
    full_ids = {event["id"] for event in session["events"]
                if event.get("kind") == "tool" and not event.get("source_event_id")}
    excerpts = []
    for event in session["events"]:
        if event.get("kind") != "tool":
            continue
        if event.get("source_event_id"):
            # An extracted line is not a second independent command. Use it
            # only when its full source event is absent from the saved session.
            if event["source_event_id"] not in full_ids:
                excerpts.append(event)
            continue
        metadata = operation_metadata(event)
        command = str(metadata["command"])
        preview = command.splitlines()[0][:300] if command else "unavailable"
        if len(command.splitlines()) > 1 or len(preview) < len(command):
            preview += " [full command in source event]"
        raw_lines = event.get("output", "").splitlines()
        for offset in range(0, len(raw_lines), window_lines):
            section = raw_lines[offset:offset + window_lines]
            if not any(line.strip() for line in section):
                continue
            lines = [{"line": offset + index + 1, "text": line}
                     for index, line in enumerate(section) if line.strip()]
            body = "\n".join(
                f"{line['line']}: {line['text'][:300]}"
                + (" [line shortened; full output in source event]" if len(line["text"]) > 300 else "")
                for line in lines
            )
            context = (
                f"Event {event['id']} | command ({metadata['command_source']}): {preview}\n"
                f"Operation: {metadata['operation']} | scope: {metadata['scope']} | "
                f"exit status: {metadata['exit_status']} | revision: {metadata['revision']}\n"
                f"Output:\n{body}"
            )
            candidates.append({
                "event_id": event["id"], "first_line": offset + 1,
                "last_line": min(offset + window_lines, len(raw_lines)),
                "lines": lines, "context": context, "command": command,
                "command_source": metadata["command_source"],
                "exit_status": metadata["exit_status"],
                "status_marker": bool(STATUS.search("\n".join(section))),
                "source_excerpt_only": False,
                "surrounding_output": "\n".join(
                    f"{index + 1}: {raw_lines[index]}"
                    for index in range(max(0, offset - 3),
                                       min(len(raw_lines), offset + window_lines + 3))
                ),
            })
    seen_excerpts = set()
    for event in excerpts:
        source_id = event["source_event_id"]
        source_line = event.get("source_line") or 1
        metadata = operation_metadata(event)
        command = str(metadata["command"])
        for offset, line in enumerate(event.get("output", "").splitlines()):
            line_number = source_line + offset
            if not line.strip() or (source_id, line_number, line) in seen_excerpts:
                continue
            seen_excerpts.add((source_id, line_number, line))
            preview = command.splitlines()[0][:300] if command else "unavailable"
            body = f"{line_number}: {line[:300]}"
            context = (
                f"Event {source_id} | command ({metadata['command_source']}): {preview}\n"
                f"Operation: {metadata['operation']} | scope: {metadata['scope']} | "
                f"exit status: {metadata['exit_status']} | revision: {metadata['revision']}\n"
                f"Output excerpt (full source event unavailable):\n{body}"
            )
            candidates.append({
                "event_id": source_id, "first_line": line_number, "last_line": line_number,
                "lines": [{"line": line_number, "text": line}], "context": context,
                "command": command, "command_source": metadata["command_source"],
                "exit_status": metadata["exit_status"],
                "status_marker": bool(STATUS.search(line)),
                "surrounding_output": body, "source_excerpt_only": True,
                "reference_event_id": event["id"],
            })
    return candidates


def shortlist_passages(claim, candidates, *, lexical_limit=48, status_each_end=12):
    """Fixed first stage shared by the lexical and neural rankers."""
    all_scores = _bm25(claim, [candidate["context"] for candidate in candidates])
    lexical = sorted(range(len(candidates)), key=lambda i: (-all_scores[i], i))[:lexical_limit]
    status = [i for i, candidate in enumerate(candidates) if candidate["status_marker"]]
    picked = set(lexical + status[:status_each_end] + status[-status_each_end:])
    indices = sorted(picked)
    return [candidates[i] for i in indices], len(candidates)


def rank_evidence(session, claim, *, ranker="bm25", model=None, top_k=3,
                  candidates=None, batch_size=16, evidence_ids=None,
                  rerank_depth=None, sort_by_length=False,
                  include_candidate_scores=False):
    """Rank identical command-linked passages with BM25 or unchanged CAPE.

    CAPE's score is a calibrated single-passage support probability used only
    for ordering. It is not a verdict on the whole finding.
    """
    if ranker not in {"bm25", "cape"}:
        raise ValueError("ranker must be bm25 or cape")
    if ranker == "cape" and model is None:
        raise ValueError("CAPE ranking requires an unchanged checkpoint")
    if top_k < 1:
        raise ValueError("top_k must be positive")
    all_candidates = candidates if candidates is not None else command_passages(session)
    selected, total = shortlist_passages(claim, all_candidates)
    if rerank_depth is not None:
        if ranker != "cape" or rerank_depth < 1:
            raise ValueError("rerank_depth requires CAPE and must be positive")
        prescores = _bm25(claim, [candidate["context"] for candidate in selected])
        order = sorted(range(len(selected)), key=lambda i: (-prescores[i], i))[:rerank_depth]
        chosen = set(order)
        selected = [candidate for i, candidate in enumerate(selected) if i in chosen]
    over_budget = []
    if model is not None:
        fitting = []
        for candidate in selected:
            count = len(model.tokenizer(candidate["context"], claim, truncation=False)["input_ids"])
            if count > model.max_length:
                over_budget.append({"event_id": candidate["event_id"],
                                    "first_line": candidate["first_line"],
                                    "last_line": candidate["last_line"], "tokens": count})
            else:
                fitting.append({**candidate, "pair_tokens": count})
        selected = fitting
    if ranker == "bm25":
        scores = _bm25(claim, [candidate["context"] for candidate in selected])
    else:
        kwargs = {"batch_size": batch_size}
        if sort_by_length:
            kwargs["sort_by_length"] = True
        scores = model.judge_pairs([candidate["context"] for candidate in selected],
                                   [claim] * len(selected), **kwargs)
    ordering = sorted(range(len(selected)), key=lambda i: (-scores[i], i))
    cited = []
    if evidence_ids:
        by_id = {event["id"]: event for event in session["events"]}
        for ref in evidence_ids:
            event = by_id.get(ref)
            if event is None:
                continue
            source_id = event.get("source_event_id", event["id"])
            source_line = event.get("source_line")
            matching = [i for i, passage in enumerate(selected)
                        if passage["event_id"] == source_id
                        and (source_line is None or passage["first_line"] <= source_line <= passage["last_line"])]
            if not matching:
                continue
            if source_line is None:
                # Prefer a result line over a shell footer or a code excerpt.
                def result_priority(index):
                    output = "\n".join(line["text"] for line in selected[index]["lines"])
                    return (int(bool(re.search(r"\b(?:OK|FAILED|PASSED|tests passed)\b", output, re.I))),
                            int(bool(re.search(r"\bRan \d+ tests\b", output, re.I))),
                            int(bool(STATUS.search(output))), scores[index], -index)
                best = max(matching, key=result_priority)
            else:
                best = max(matching, key=lambda i: (scores[i], -i))
            if best not in cited:
                cited.append(best)
    ordering = cited[:top_k] + [i for i in ordering if i not in cited][:max(0, top_k - len(cited))]
    result = {
        "ranker": ranker, "claim": claim, "total_windows": total,
        "candidate_windows": len(selected), "over_budget": over_budget,
        "rerank_depth": rerank_depth,
        "score_kind": "bm25" if ranker == "bm25" else "single_passage_cape_probability",
        "explicit_citations_prioritized": bool(evidence_ids),
        "passages": [
            {**{key: value for key, value in selected[i].items() if key != "status_marker"},
             "score": float(scores[i]), "rank": rank + 1,
             "selection": "explicit" if i in cited else "ranked"}
            for rank, i in enumerate(ordering)
        ],
    }
    if include_candidate_scores:
        result["candidate_scores"] = [float(score) for score in scores]
    return result
