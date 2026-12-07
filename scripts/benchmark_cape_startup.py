"""Cold Python-process startup, model load, and first judgment."""
from __future__ import annotations

import argparse
import json
import time

START = time.perf_counter()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("eager", "onnx"), default="eager")
    parser.add_argument("--checkpoint", default="checkpoints/cape_mix_v1.pt")
    parser.add_argument("--onnx-export", default="checkpoints/cape_mix_v1_fp32.onnx")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if args.backend == "onnx":
        from cape.onnx_inference import ONNXCAPE
        model = ONNXCAPE.from_export(args.onnx_export, threads=args.threads)
    else:
        import torch
        from cape import CAPE
        torch.set_num_threads(args.threads)
        model = CAPE.from_checkpoint(args.checkpoint, device=args.device)
    loaded = time.perf_counter() - START
    score = model.judge("A test command exited with status zero and reported one passed test.",
                        "One test passed.")
    print(json.dumps({"backend": args.backend, "device": str(model.device),
                      "cold_load_s": loaded, "cold_first_judgment_s": time.perf_counter() - START,
                      "first_score": score}))


if __name__ == "__main__":
    main()
