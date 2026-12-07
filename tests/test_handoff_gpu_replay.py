"""The replay bundle must bind every scored passage to its frozen source."""
import hashlib

import pytest

from scripts.benchmark_handoff_gpu_replay import validate_bundle


def test_gpu_replay_rejects_changed_passage_and_checkpoint(tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"frozen weights")
    passage = "recorded command and output"
    bundle = {
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "pair_count": 1,
        "rows": [{"candidates": [{"context": passage,
                                   "context_sha256": hashlib.sha256(passage.encode()).hexdigest()}]}],
    }
    validate_bundle(bundle, checkpoint)
    bundle["rows"][0]["candidates"][0]["context"] = "changed output"
    with pytest.raises(ValueError, match="passage hash"):
        validate_bundle(bundle, checkpoint)
    bundle["rows"][0]["candidates"][0]["context"] = passage
    checkpoint.write_bytes(b"changed weights")
    with pytest.raises(ValueError, match="checkpoint hash"):
        validate_bundle(bundle, checkpoint)


def test_gpu_replay_rejects_missing_pairs(tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"weights")
    bundle = {"checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              "pair_count": 2, "rows": [{"candidates": []}]}
    with pytest.raises(ValueError, match="pair count"):
        validate_bundle(bundle, checkpoint)
