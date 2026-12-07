"""Recorded command provenance and the scope of an observed operation."""
from __future__ import annotations

import shlex
import re


def _command_words(command):
    # A shell prefix and environment assignments do not change the operation.
    # We deliberately parse only a simple last command, never execute text.
    tail = command.splitlines()[0].rsplit("&&", 1)[-1].strip() if command else ""
    try:
        words = shlex.split(tail)
    except ValueError:
        words = tail.split()
    while words and (words[0] in {"env", "time"} or
                     re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*=.*", words[0])):
        words.pop(0)
    return words


def operation_metadata(event):
    """Describe metadata without promoting transcript text into recorder facts."""
    source = event.get("command_source", "unverified")
    command = event.get("command")
    if source != "recorder":
        lines = (command or "").splitlines()
        return {
            "command_source": "reported" if command else "unavailable",
            "command": command or "unavailable",
            "command_preview": lines[0] if lines else "unavailable",
            "omitted_command_body": "\n".join(lines[1:]),
            "operation": "unavailable",
            "scope": "unavailable",
            "test_selection": "unavailable",
            "exit_status": "unavailable",
            "revision": "unavailable",
            "revision_kind": "unavailable",
            "source_event_id": event.get("source_event_id", event["id"]),
            "source_line": event.get("source_line"),
        }
    command = command or ""
    lines = command.splitlines()
    first_line = lines[0] if lines else ""
    words = _command_words(command)
    program = words[0].rsplit("/", 1)[-1] if words else ""
    operation = "other_command"
    scope = "unavailable"
    selection = "unavailable"
    if program in {"pytest", "py.test"} or (
        program.startswith("python") and len(words) >= 3
        and words[1:3] == ["-m", "pytest"]
    ):
        operation = "pytest"
        args = words[3:] if words[1:3] == ["-m", "pytest"] else words[1:]
        chosen = []
        for index, word in enumerate(args):
            if word in {"-k", "-m"} and index + 1 < len(args):
                chosen.append(f"{word} {args[index + 1]}")
            elif not word.startswith("-") and (index == 0 or args[index - 1] not in {"-k", "-m"}):
                chosen.append(word)
        if chosen:
            scope = "targeted_test"
            selection = " ".join(chosen)
        else:
            scope = "suite"
    elif program.startswith("python") and len(words) >= 2:
        operation = "python_script"
        scope = words[1]
        if words[1:3] == ["-m", "py_compile"]:
            operation = "compile_check"
            scope = " ".join(words[3:]) or "unavailable"
        elif len(words) >= 3 and words[1].endswith("manage.py") and words[2] == "test":
            operation = "django_test"
            selection = " ".join(word for word in words[3:] if not word.startswith("-")) or "unavailable"
            scope = "targeted_test" if selection != "unavailable" else "suite"
        if words[1].endswith("runtests.py") and len(words) > 2:
            operation = "custom_test_runner"
            selection = " ".join(words[2:])
            scope = "targeted_test"
    elif program in {"rg", "grep", "search_file", "find_file"}:
        operation = "source_search"
        scope = " ".join(words[1:]) or "unavailable"
    elif program in {"open", "cat", "sed"}:
        operation = "file_read"
        scope = " ".join(words[1:]) or "unavailable"
    elif program in {"edit", "create"}:
        operation = "file_edit"
        scope = words[1] if len(words) > 1 else "unavailable"
    elif program in {"ls", "find"}:
        operation = "file_listing"
        scope = " ".join(words[1:]) or "current directory"
    exit_code = event.get("exit_code", event.get("result", {}).get("exit_code"))
    return {
        "command_source": "recorder",
        "command": command or "unavailable",
        "command_preview": first_line or "unavailable",
        "omitted_command_body": "\n".join(lines[1:]),
        "operation": operation,
        "scope": scope,
        "test_selection": selection,
        "exit_status": exit_code if exit_code is not None else "unavailable",
        "revision": event.get("revision") or "unavailable",
        "revision_kind": event.get("revision_kind", "unavailable"),
        "source_event_id": event.get("source_event_id", event["id"]),
        "source_line": event.get("source_line"),
    }


def operation_header(event, *, include_body=False):
    data = operation_metadata(event)
    preview = data.get("command_preview", str(data["command"]).splitlines()[0])
    body = data.get("omitted_command_body", "")
    if body and include_body:
        preview = data["command"]
    elif body:
        preview += f" [command body omitted: {len(body.splitlines())} lines]"
    return (
        f"Event {data['source_event_id']} | command ({data['command_source']}): {preview}\n"
        f"Operation: {data['operation']} | scope: {data['scope']} | "
        f"test selection: {data['test_selection']} | exit status: {data['exit_status']} | "
        f"revision ({data['revision_kind']}): {data['revision']}\nOutput:"
    )
