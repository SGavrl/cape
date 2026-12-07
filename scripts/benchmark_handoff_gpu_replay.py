"""CUDA replay of frozen passage judgments, one request and one claim at a time."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path

import torch

from cape import CAPE
from scripts.benchmark import percentile


def validate_bundle(bundle: dict, checkpoint: Path) -> None:
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != bundle["checkpoint_sha256"]:
        raise ValueError("checkpoint hash differs from replay bundle")
    if sum(len(row["candidates"]) for row in bundle["rows"]) != bundle["pair_count"]:
        raise ValueError("bundle pair count differs")
    for row in bundle["rows"]:
        for pair in row["candidates"]:
            if hashlib.sha256(pair["context"].encode()).hexdigest() != pair["context_sha256"]:
                raise ValueError("bundle passage hash differs")


def summarize(times):
    return {"p50_ms": statistics.median(times), "p95_ms": percentile(times, .95),
            "repeats": len(times)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", default="evaluation/handoff_gpu_replay.json")
    parser.add_argument("--checkpoint", default="checkpoints/cape_mix_v1.pt")
    parser.add_argument("--output", default="evaluation/handoff_gpu_replay_results.json")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--single-repeats", type=int, default=30)
    parser.add_argument("--claim-repeats", type=int, default=3)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; no GPU timing was recorded")
    if args.threads < 1 or args.batch_size < 1 or args.single_repeats < 1 or args.claim_repeats < 1:
        parser.error("thread, batch and repeat counts must be positive")
    bundle_path = Path(args.bundle)
    bundle = json.loads(bundle_path.read_text())
    validate_bundle(bundle, Path(args.checkpoint))
    torch.set_num_threads(args.threads)
    started = time.perf_counter()
    model = CAPE.from_checkpoint(args.checkpoint, device="cuda")
    torch.cuda.synchronize()
    cold_ms = (time.perf_counter() - started) * 1000
    if model.device.type != "cuda" or next(model.model.parameters()).device.type != "cuda":
        raise RuntimeError("model is not actually on CUDA")
    torch.cuda.reset_peak_memory_stats()
    rows = bundle["rows"]
    representative = rows[len(rows) // 2]
    example = representative["candidates"][len(representative["candidates"]) // 2]
    results = {}
    for label, dtype in (("fp32", None), ("fp16", torch.float16), ("bf16", torch.bfloat16)):
        model.inference_dtype = dtype
        torch.cuda.reset_peak_memory_stats()
        try:
            for _ in range(3):
                model.judge(example["context"], representative["claim"])
            torch.cuda.synchronize()
            single = []
            for _ in range(args.single_repeats):
                start = time.perf_counter()
                model.judge(example["context"], representative["claim"])
                torch.cuda.synchronize()
                single.append((time.perf_counter() - start) * 1000)
            claim_times = []
            reference_diffs = []
            threshold_flips = {"0.53": 0, "0.615738": 0}
            top3_changed = 0
            for row in rows:
                contexts = [item["context"] for item in row["candidates"]]
                claims = [row["claim"]] * len(contexts)
                model.judge_pairs(contexts, claims, batch_size=args.batch_size, sort_by_length=True)
                for _ in range(args.claim_repeats):
                    start = time.perf_counter()
                    scores = model.judge_pairs(contexts, claims, batch_size=args.batch_size, sort_by_length=True)
                    torch.cuda.synchronize()
                    claim_times.append((time.perf_counter() - start) * 1000)
                refs = [item["cpu_probability"] for item in row["candidates"]]
                reference_diffs.extend(abs(score - ref) for score, ref in zip(scores, refs))
                for threshold in (0.53, 0.615738034248352):
                    key = "0.53" if threshold == 0.53 else "0.615738"
                    threshold_flips[key] += sum((score >= threshold) != (ref >= threshold)
                                                for score, ref in zip(scores, refs))
                top3_changed += sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:3] != sorted(
                    range(len(refs)), key=lambda i: (-refs[i], i))[:3]
            results[label] = {"single_judge": summarize(single), "full_claim": summarize(claim_times),
                              "max_abs_score_diff_vs_cpu": max(reference_diffs),
                              "median_abs_score_diff_vs_cpu": statistics.median(reference_diffs),
                              "threshold_flips": threshold_flips, "top3_changed": top3_changed,
                              "peak_cuda_mib": torch.cuda.max_memory_allocated() / 2**20}
        except (RuntimeError, ValueError) as exc:
            results[label] = {"error": str(exc)}
    output = {"bundle_sha256": hashlib.sha256(bundle_path.read_bytes()).hexdigest(),
              "checkpoint_sha256": bundle["checkpoint_sha256"],
              "gpu": torch.cuda.get_device_name(), "device": str(model.device),
              "torch": torch.__version__, "python": platform.python_version(),
              "threads": args.threads, "batch_size": args.batch_size,
              "single_pair": {"session_id": representative["session_id"],
                              "finding_id": representative["finding_id"],
                              "event_id": example["event_id"],
                              "first_line": example["first_line"],
                              "last_line": example["last_line"],
                              "pair_tokens": example["pair_tokens"]},
              "claim_candidate_count": [len(row["candidates"]) for row in rows],
              "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
              "tf32_cudnn": torch.backends.cudnn.allow_tf32,
              "cold_start_ms": cold_ms, "claims": len(rows), "pairs": bundle["pair_count"],
              "results": results}
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
