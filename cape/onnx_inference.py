"""Optional ONNX Runtime backend for exported cross-encoder checkpoints."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from transformers import AutoTokenizer

from .calibration import calibrated_probabilities


class ONNXCAPE:
    """Apply the original pair tokenizer and calibration to an exported model.

    Importing this module does not require onnxruntime. It is needed only when
    loading an export. The default ``CAPE.from_checkpoint`` path stays eager.
    """

    architecture = "cross_encoder"

    def __init__(self, session, tokenizer, metadata):
        self.session = session
        self.tokenizer = tokenizer
        self.metadata = metadata
        self.max_length = int(metadata["max_length"])
        self.calibration = metadata["calibration"]
        self.device = torch.device("cpu")
        self.checkpoint_path = metadata["checkpoint_path"]
        self.forward_calls = 0

    @classmethod
    def from_export(cls, path: str | Path, *, threads: int = 6,
                    verify_checkpoint: bool = True,
                    allow_untrained_probe: bool = False):
        if threads < 1:
            raise ValueError("threads must be positive")
        path = Path(path)
        metadata = json.loads(path.with_suffix(".json").read_text())
        if metadata.get("untrained_layer_probe") and not allow_untrained_probe:
            raise ValueError("untrained layer probes cannot be used as CAPE probability backends")
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("Install CAPE's optional 'onnx' extra to use this backend") from exc
        if metadata["architecture"] != "cross_encoder":
            raise ValueError("ONNX export must be a cross-encoder checkpoint")
        checkpoint_path = Path(metadata["checkpoint_path"])
        if not checkpoint_path.is_absolute():
            checkpoint_path = path.parent / checkpoint_path
        if verify_checkpoint and checkpoint_path.exists():
            actual = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
            if actual != metadata["checkpoint_sha256"]:
                raise ValueError("the source checkpoint has changed")
        if verify_checkpoint and metadata.get("onnx_sha256"):
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != metadata["onnx_sha256"]:
                raise ValueError("the ONNX export has changed")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        if session.get_providers()[0] != "CPUExecutionProvider":
            raise RuntimeError("ONNX Runtime did not select the CPU provider")
        tokenizer_dir = metadata.get("tokenizer_dir")
        if tokenizer_dir:
            tokenizer_path = path.parent / tokenizer_dir
            if not tokenizer_path.is_dir():
                raise FileNotFoundError(f"ONNX tokenizer files not found: {tokenizer_path}")
        else:
            tokenizer_path = metadata["backbone"]
        metadata["checkpoint_path"] = str(checkpoint_path)
        return cls(session, AutoTokenizer.from_pretrained(tokenizer_path), metadata)

    def _batch_scores(self, encoded) -> list[float]:
        feeds = {name: np.asarray(encoded[name], dtype=np.int64)
                 for name in ("input_ids", "attention_mask")}
        logits = self.session.run(["logits"], feeds)[0]
        self.forward_calls += 1
        if not np.isfinite(logits).all():
            raise RuntimeError("ONNX CAPE produced non-finite logits")
        calibrated = calibrated_probabilities(torch.from_numpy(logits), self.calibration)
        return [float(value) for value in calibrated.tolist()]

    def judge_pairs(self, contexts: Sequence[str], assertions: Sequence[str], *,
                    batch_size: int = 8, sort_by_length: bool = False) -> list[float]:
        contexts, assertions = list(contexts), list(assertions)
        if len(contexts) != len(assertions):
            raise ValueError("contexts and assertions must have equal length")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if not contexts:
            return []
        if sort_by_length:
            encoded = self.tokenizer(contexts, assertions, truncation=True,
                                     max_length=self.max_length, padding=False)
            lengths = [len(row) for row in encoded["input_ids"]]
            order = sorted(range(len(contexts)), key=lambda i: (lengths[i], i))
            result = [0.0] * len(contexts)
            for start in range(0, len(order), batch_size):
                ids = order[start:start + batch_size]
                width = max(lengths[i] for i in ids)
                batch = {
                    key: [encoded[key][i] + [self.tokenizer.pad_token_id if key == "input_ids" else 0]
                          * (width - lengths[i]) for i in ids]
                    for key in ("input_ids", "attention_mask")
                }
                scores = self._batch_scores(batch)
                for index, value in zip(ids, scores):
                    result[index] = value
            return result
        result = []
        for start in range(0, len(contexts), batch_size):
            batch = self.tokenizer(contexts[start:start + batch_size],
                                   assertions[start:start + batch_size],
                                   return_tensors="np", padding=True, truncation=True,
                                   max_length=self.max_length)
            result.extend(self._batch_scores(batch))
        return result

    def judge(self, context: str, assertion: str) -> float:
        return self.judge_pairs([context], [assertion], batch_size=1)[0]

    def judge_many(self, context: str, assertions: Sequence[str], *,
                   batch_size: int = 8) -> list[float]:
        assertions = list(assertions)
        return self.judge_pairs([context] * len(assertions), assertions, batch_size=batch_size)
