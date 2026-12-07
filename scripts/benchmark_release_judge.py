"""Resident single-judge and claim timings on a saved pair bundle."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import time
from pathlib import Path

from scripts.benchmark import percentile


def summary(values):
    return {"p50_ms": statistics.median(values),
            "p95_ms": percentile(values, 0.95), "repeats": len(values)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--backend", choices=("onnx", "eager"), default="onnx")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--checkpoint", default="checkpoints/cape_mix_v1.pt")
    parser.add_argument("--onnx-export", default="checkpoints/cape_mix_v1_fp32.onnx")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--claim-repeats", type=int, default=5)
    args = parser.parse_args()
    if args.backend == "onnx" and args.device != "cpu":
        parser.error("ONNX export uses CPU")
    bundle_path = Path(args.bundle)
    bundle = json.loads(bundle_path.read_text())
    if hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest() != bundle["checkpoint_sha256"]:
        raise ValueError("checkpoint does not match the bundle")
    for row in bundle["rows"]:
        for pair in row["candidates"]:
            if hashlib.sha256(pair["context"].encode()).hexdigest() != pair["context_sha256"]:
                raise ValueError("passage does not match the bundle")
    if args.backend == "onnx":
        from cape.onnx_inference import ONNXCAPE
        start = time.perf_counter()
        model = ONNXCAPE.from_export(args.onnx_export, threads=args.threads)
    else:
        import torch
        from cape import CAPE
        torch.set_num_threads(args.threads)
        start = time.perf_counter()
        model = CAPE.from_checkpoint(args.checkpoint, device=args.device)
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
    load_ms = (time.perf_counter() - start) * 1000

    def synchronize():
        if args.device == "cuda":
            import torch
            torch.cuda.synchronize()

    samples = {}
    for length in (62, 107, 205):
        matches = [(row, pair) for row in bundle["rows"] for pair in row["candidates"]
                   if pair["pair_tokens"] == length]
        if not matches:
            raise ValueError(f"bundle lacks {length}-token sample")
        row, pair = matches[0]
        samples[length] = (row["claim"], pair)
    first_claim, first_pair = samples[107]
    first_start = time.perf_counter()
    first_score = model.judge(first_pair["context"], first_claim)
    synchronize()
    cold_first_ms = (time.perf_counter() - first_start) * 1000
    timings = {}
    for length, (claim, pair) in samples.items():
        for _ in range(5):
            model.judge(pair["context"], claim)
        synchronize()
        values = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            model.judge(pair["context"], claim)
            synchronize()
            values.append((time.perf_counter() - start) * 1000)
        timings[str(length)] = {**summary(values), "event_id": pair["event_id"]}
    row = bundle["rows"][0]
    contexts = [pair["context"] for pair in row["candidates"]]
    claims = [row["claim"]] * len(contexts)
    model.judge_pairs(contexts, claims, batch_size=16, sort_by_length=True)
    synchronize()
    claim_values = []
    for _ in range(args.claim_repeats):
        start = time.perf_counter()
        model.judge_pairs(contexts, claims, batch_size=16, sort_by_length=True)
        synchronize()
        claim_values.append((time.perf_counter() - start) * 1000)
    print(json.dumps({"backend": args.backend, "device": str(model.device),
                      "python": platform.python_version(), "threads": args.threads,
                      "load_average_at_end": os.getloadavg(), "bundle_sha256": hashlib.sha256(bundle_path.read_bytes()).hexdigest(),
                      "model_load_ms": load_ms, "first_107_token_judge_ms": cold_first_ms,
                      "first_score": first_score, "single_judge": timings,
                      "full_claim": {**summary(claim_values), "candidates": len(contexts)}}, indent=2))


if __name__ == "__main__":
    main()
