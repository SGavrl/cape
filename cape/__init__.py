"""Public CAPE API with lazy model imports for lightweight handoff replay."""

__all__ = [
    "BooleanAnswer",
    "BooleanQuestion",
    "CAPE",
    "ChoiceQuestion",
    "ChoiceResult",
    "EncodedContext",
    "OrderedScoreQuestion",
    "OrderedScoreResult",
]


def __getattr__(name):
    if name in {"CAPE", "ChoiceResult", "EncodedContext"}:
        from . import inference
        return getattr(inference, name)
    if name in {"BooleanAnswer", "BooleanQuestion", "ChoiceQuestion",
                "OrderedScoreQuestion", "OrderedScoreResult"}:
        from . import decisions
        return getattr(decisions, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
