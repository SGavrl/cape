import argparse
import json
from pathlib import Path

from cape.handoff import HandoffVerifier, render_handoff, render_handoff_compact
from cape.handoff_retrieval import command_passages, rank_evidence
from cape.operation import operation_metadata


def inspect_event(session, event_id):
    event = next((item for item in session["events"] if item["id"] == event_id), None)
    if event is None:
        excerpts = [item for item in session["events"] if item.get("source_event_id") == event_id]
        if not excerpts:
            raise ValueError(f"event not found: {event_id}")
        metadata = operation_metadata(excerpts[0])
        lines = [f"Event {event_id}: full source output unavailable in this saved session",
                 f"Command ({metadata['command_source']}): {metadata['command']}",
                 "Saved excerpts:"]
        for excerpt in excerpts:
            start = excerpt.get("source_line") or 1
            lines.extend(f"{start + offset}: {line}" for offset, line in
                         enumerate(excerpt.get("output", "").splitlines()))
        return "\n".join(lines)
    metadata = operation_metadata(event)
    lines = [f"Event {event_id}", f"Command ({metadata['command_source']}): {metadata['command']}",
             f"Exit status: {metadata['exit_status']}",
             f"Revision ({metadata['revision_kind']}): {metadata['revision']}", "Output:"]
    lines.extend(f"{number}: {line}" for number, line in enumerate(event.get("output", "").splitlines(), 1))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Replay a coding-agent handoff")
    parser.add_argument("session")
    parser.add_argument("--checkpoint", default="cape_mix_v1.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--backend", choices=("eager", "onnx"), default="eager")
    parser.add_argument("--onnx-export", default="cape_mix_v1_fp32.onnx")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--sort-length", action="store_true")
    parser.add_argument("--autocast", choices=("off", "fp16", "bf16"), default="off",
                        help="Optional eager CUDA inference; calibration remains FP32")
    parser.add_argument("--rerank-depth", type=int, choices=(4, 8, 16),
                        help="BM25 shortlist depth before optional CAPE reranking")
    parser.add_argument("--threshold", type=float, default=0.53)
    parser.add_argument("--evidence-mode", choices=("output_only", "operation_aware"),
                        default="operation_aware",
                        help="Include recorded command, scope, status, and revision in CAPE evidence")
    parser.add_argument("--enable-neural-fallback", action="store_true",
                        help="Opt in to CAPE scoring when recorder checks abstain")
    parser.add_argument("--ranker", choices=("bm25", "cape", "none"), default="bm25",
                        help="Rank citations for open claims; this never changes a verdict")
    parser.add_argument("--full", action="store_true", help="Show every original finding and cited line")
    parser.add_argument("--inspect", metavar="EVENT_ID",
                        help="Show the complete recorded command and numbered output for one event")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.threads < 1 or args.batch_size < 1:
        parser.error("threads and batch size must be positive")
    if args.autocast != "off" and (args.device != "cuda" or args.backend != "eager"):
        parser.error("autocast requires the eager CUDA backend")
    session = json.loads(Path(args.session).read_text())
    if args.inspect:
        print(inspect_event(session, args.inspect))
        return
    cape = None
    if args.enable_neural_fallback or args.ranker == "cape":
        if args.backend == "onnx":
            if args.device != "cpu":
                parser.error("the optional ONNX backend currently supports CPU only")
            from cape.onnx_inference import ONNXCAPE
            cape = ONNXCAPE.from_export(args.onnx_export, threads=args.threads)
        else:
            from cape import CAPE
            if args.device == "cpu":
                import torch
                torch.set_num_threads(args.threads)
            cape = CAPE.from_checkpoint(args.checkpoint, device=args.device)
            if args.autocast != "off":
                import torch
                cape.inference_dtype = torch.float16 if args.autocast == "fp16" else torch.bfloat16
    report = HandoffVerifier(cape if args.enable_neural_fallback else None,
                             args.threshold, evidence_mode=args.evidence_mode).verify(session)
    retrieval = {}
    if args.ranker != "none":
        candidates = command_passages(session)
        original_findings = {finding["id"]: finding for finding in session["handoff"]["findings"]}
        for item in report["findings"]:
            if item["verdict"] in {"insufficient_evidence", "open_hypothesis"}:
                retrieval[item["id"]] = rank_evidence(
                    session, item["claim"], ranker=args.ranker,
                    model=cape if args.ranker == "cape" else None,
                    candidates=candidates,
                    evidence_ids=original_findings[item["id"]].get("evidence_ids"),
                    batch_size=args.batch_size,
                    sort_by_length=args.sort_length,
                    rerank_depth=args.rerank_depth if args.ranker == "cape" else None,
                )
    if args.json:
        print(json.dumps({**report, "retrieval": retrieval}, indent=2))
    elif args.full:
        print(render_handoff(report))
        if retrieval:
            print("\nRelated passages (citations only; verdicts unchanged):")
            for finding_id, ranked in retrieval.items():
                print(f"  {finding_id}:")
                for passage in ranked["passages"]:
                    print(f"    {passage['event_id']}:{passage['first_line']}-{passage['last_line']} "
                          f"score={passage['score']:.4f} command={passage['command'].splitlines()[0][:100]}")
    else:
        print(render_handoff_compact(report, retrieval))


if __name__ == "__main__":
    main()
