import numpy as np
import pytest
import json

from cape.onnx_inference import ONNXCAPE


class PairTokenizer:
    pad_token_id = 0

    def __call__(self, contexts, assertions, *, padding=False, return_tensors=None,
                 truncation=True, max_length=256):
        assert truncation and max_length == 256
        rows = [[(ord(char) % 11) + 1 for char in (context + assertion)[:max_length]]
                for context, assertion in zip(contexts, assertions)]
        if padding:
            width = max(map(len, rows))
            rows = [row + [0] * (width - len(row)) for row in rows]
        result = {"input_ids": rows,
                  "attention_mask": [[int(value != 0) for value in row] for row in rows]}
        if return_tensors == "np":
            return {key: np.asarray(value, dtype=np.int64) for key, value in result.items()}
        return result


class PairSession:
    def run(self, outputs, feeds):
        assert outputs == ["logits"]
        values = feeds["input_ids"].sum(axis=1).astype(np.float32) / 100
        return [values]


def test_onnx_pair_scoring_preserves_order_and_duplicates():
    model = ONNXCAPE(PairSession(), PairTokenizer(), {
        "max_length": 256, "calibration": {"method": "temperature", "temperature": 1},
        "checkpoint_path": "example.pt",
    })
    contexts = ["a", "longer", "a", "medium"]
    assertions = ["claim", "claim", "claim", "other"]
    normal = model.judge_pairs(contexts, assertions, batch_size=2)
    sorted_scores = model.judge_pairs(contexts, assertions, batch_size=2, sort_by_length=True)
    repeated = [model.judge(context, assertion)
                for context, assertion in zip(contexts, assertions)]
    assert sorted_scores == pytest.approx(normal, abs=1e-7)
    assert sorted_scores == pytest.approx(repeated, abs=1e-7)
    assert sorted_scores[0] == sorted_scores[2]
    assert model.judge_pairs([], [], sort_by_length=True) == []
    with pytest.raises(ValueError):
        model.judge_pairs(["a"], ["one", "two"])
    with pytest.raises(ValueError):
        model.judge_pairs(["a"], ["one"], batch_size=0)


def test_onnx_rejects_nonfinite_logits():
    class BrokenSession:
        def run(self, outputs, feeds):
            return [np.asarray([np.nan], dtype=np.float32)]

    model = ONNXCAPE(BrokenSession(), PairTokenizer(), {
        "max_length": 256, "calibration": {"method": "temperature", "temperature": 1},
        "checkpoint_path": "example.pt",
    })
    with pytest.raises(RuntimeError, match="non-finite"):
        model.judge("a", "b")


def test_untrained_probe_cannot_be_loaded_as_probability_backend(tmp_path):
    export = tmp_path / "probe.onnx"
    export.with_suffix(".json").write_text(json.dumps({"untrained_layer_probe": True}))
    with pytest.raises(ValueError, match="untrained layer probes"):
        ONNXCAPE.from_export(export, verify_checkpoint=False)
