"""Score a recorded test result and replay the scope-aware handoff."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from cape.handoff import HandoffVerifier, render_handoff_compact
from cape.operation import operation_metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", default="examples/recorded_test_session.json")
    parser.add_argument("--checkpoint", default="checkpoints/cape_mix_v1.pt")
    parser.add_argument("--onnx-export", default="checkpoints/cape_mix_v1_fp32.onnx")
    parser.add_argument("--backend", choices=("onnx", "eager"), default="onnx")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if args.backend == "onnx":
        if args.device != "cpu":
            parser.error("the ONNX export uses CPU; choose --backend eager for CUDA")
        from cape.onnx_inference import ONNXCAPE
        model = ONNXCAPE.from_export(args.onnx_export, threads=args.threads)
    else:
        import torch
        from cape import CAPE
        if args.device == "cpu":
            torch.set_num_threads(args.threads)
        model = CAPE.from_checkpoint(args.checkpoint, device=args.device)
    session = json.loads(Path(args.session).read_text())
    event = session["events"][0]
    context = (f"Recorded command: {event['command']}\n"
               f"Exit status: {event['exit_code']}\n"
               f"Revision: {event['revision']}\n"
               f"Output:\n{event['output']}")
    print(f"Backend: {args.backend} ({model.device})")
    for finding in session["handoff"]["findings"]:
        probability = model.judge(context, finding["claim"])
        print(f"judge={probability:.6f}  {finding['claim']}")
    metadata = operation_metadata(event)
    print(f"Recorded scope: {metadata['scope']} "
          f"(selection={metadata['test_selection']}, exit={metadata['exit_status']})")
    print("\n" + render_handoff_compact(
        HandoffVerifier(evidence_mode="operation_aware").verify(session)))


if __name__ == "__main__":
    main()
