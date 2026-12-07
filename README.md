# CAPE

CAPE is a Calibrated Assertion Probability Estimator. Given a context and a
natural-language assertion, it returns an estimated probability that the
assertion is warranted by the context, allowing ordinary background knowledge.
Topical association or unsupported plausibility alone is not support.

## Six-layer judge quickstart

The `cape-judge-v1-rc1` release contains the wheel, six-layer checkpoint,
ONNX FP32 export, tokenizer, recorded example, Nix shell, and a checksum
manifest. To test a local staging server, set
`CAPE_ASSET_BASE_URL=http://127.0.0.1:18473`. From an empty directory on NixOS:

```bash
set -euo pipefail
base=${CAPE_ASSET_BASE_URL:-https://github.com/SGavrl/cape/releases/download/cape-judge-v1-rc1}
base=${base%/}
for file in SHA256SUMS cape_ai-0.1.0-py3-none-any.whl cape_mix_v1.pt cape_mix_v1_fp32.onnx cape_mix_v1_fp32.json tokenizer.tar.gz recorded_test_session.json release-runtime.txt shell.nix; do
  curl -q --fail --location --silent --show-error "$base/$file" --output "$file" || exit 1
done
sha256sum -c SHA256SUMS
tar -xzf tokenizer.tar.gz --one-top-level=tokenizer
env -u TMP -u TMPDIR -u TEMP nix-shell --run 'python -m venv .venv && .venv/bin/python -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu && .venv/bin/python -m pip install "./cape_ai-0.1.0-py3-none-any.whl[onnx]" -c release-runtime.txt'
env -u TMP -u TMPDIR -u TEMP nix-shell --run '.venv/bin/python -' <<'PY'
import json
from cape.onnx_inference import ONNXCAPE
event = json.load(open("recorded_test_session.json"))["events"][0]
context = (f"Recorded command: {event['command']}\nExit status: {event['exit_code']}\n"
           f"Revision: {event['revision']}\nOutput:\n{event['output']}")
cape = ONNXCAPE.from_export("cape_mix_v1_fp32.onnx", threads=6)
print(f"{cape.judge(context, 'The selected test passed.'):.6f}")
PY
env -u TMP -u TMPDIR -u TEMP nix-shell --run '.venv/bin/cape-verify-handoff recorded_test_session.json'
```

In Python, load the CPU backend with
`ONNXCAPE.from_export("cape_mix_v1_fp32.onnx", threads=6)` and call
`judge(context, assertion)`. The tokenizer and model config are from the
[DeBERTa-v3-small model](https://huggingface.co/microsoft/deberta-v3-small)
at revision `a36c739020e01763fe789b4b85e2df55d6180012`.
On a machine with CUDA-enabled PyTorch, use
`CAPE.from_checkpoint("cape_mix_v1.pt", device="cuda")` for the measured
eager FP32 GPU path. The installed handoff CLI ranks citations with BM25 and
keeps neural promotion off by default. The four-layer student is experimental
and is not a release asset.

```python
from cape import CAPE

cape = CAPE.from_checkpoint("cape_mix_v1.pt")
probability = cape.judge(
    context="The customer says their card was charged twice.",
    assertion="This is a billing issue.",
)
print(probability)
```

CAPE also supports batched scoring with `judge_many()` and choosing among
named alternatives with `choose()`. See `examples/basic.py` for a complete
example.

## Installation

CAPE requires Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

## Data preparation

Generated datasets are written under `data/`, which is excluded from Git.

Prepare CAPE-Mix-v1:

```bash
python scripts/prepare_mix.py
```

Prepare the v1.1 datasets after CAPE-Mix-v1 has been generated:

```bash
python scripts/prepare_v1_1.py
```

The v1.1 preparation step combines CAPE-Mix-v1 with public entailment and
question-answering datasets and deterministic synthetic reasoning examples.
It writes `data/v1_1_train.jsonl`, `data/v1_1_validation.jsonl`, and
`data/v1_1_test.jsonl`.

Additional training examples can be merged from ordinary JSONL files:

```bash
python scripts/prepare_v1_1.py \
  --extra-train-data path/to/extra.jsonl
```

The option may be repeated. It can also be configured with the platform path
separator:

```bash
CAPE_EXTRA_TRAIN_DATA=path/to/extra.jsonl python scripts/prepare_v1_1.py
```

Each JSONL row must contain `context`, `assertion`, and a numeric `label`
between 0 and 1. The optional `source` field defaults to `supplemental`.

### v1.2 experiments

The v1.2 work is an experiment suite; no v1.2 model is accepted until its
semantic, calibration, retention, and efficiency results are measured. Prepare
its public and deterministic data after preparing v1.1:

```bash
python scripts/prepare_v1_2.py
python scripts/prepare_robustness.py
python scripts/prepare_workflows.py
```

The generic v1.2 row schema uses `target` for warranted support and may include
`nli_label`, `relevance_label`, or `strength_label`. Missing auxiliary labels
are masked. Legacy `label` rows remain supported. See
[`docs/v1_2.md`](docs/v1_2.md) for the semantic contract, data provenance,
holdout policy, architecture candidates, and experiment protocol.

## Training

Training is configured with environment variables and requires CUDA:

```bash
CAPE_TRAIN_PATH=data/v1_1_train.jsonl \
CAPE_VAL_PATH=data/v1_1_validation.jsonl \
CAPE_CHECKPOINT_DIR=checkpoints/cape_v1_1 \
python scripts/train.py
```

Available settings include `CAPE_MODEL_NAME`, `CAPE_BATCH_SIZE`,
`CAPE_MAX_LENGTH`, `CAPE_EPOCHS`, and `CAPE_LEARNING_RATE`. Set
`CAPE_INIT_CHECKPOINT` to initialize a run from an existing compatible CAPE
checkpoint. Checkpoints are written beneath `checkpoints/` and excluded from
Git.

Train a v1.2 candidate on CUDA with `scripts/train_v1_2.py`. The default is the
multi-task cross-encoder; `cross_encoder` is the scalar control and
`shared_context_multitask` is the fan-out prototype:

```bash
CAPE_ARCHITECTURE=cross_encoder_multitask \
CAPE_INIT_CHECKPOINT=checkpoints/cape_v1_1.pt \
CAPE_CHECKPOINT_DIR=checkpoints/cape_v1_2_multitask \
python -u scripts/train_v1_2.py
```

## Calibration and evaluation

Apply temperature calibration to a trained checkpoint:

```bash
python scripts/calibrate.py \
  --checkpoint checkpoints/cape_v1_1/best.pt \
  --validation data/v1_1_validation.jsonl \
  --output checkpoints/cape_v1_1.pt \
  --model-version cape-v1.1
```

Evaluate one or more checkpoints:

```bash
python scripts/evaluate.py \
  --checkpoints checkpoints/cape_v1_1.pt \
  --data data/v1_1_test.jsonl \
  --output-dir evaluation/cape_v1_1
```

Evaluation output is written beneath `evaluation/`, which is excluded from
Git. Frozen project results that are useful for comparison live in
`benchmarks/`.

## Command-line tools

Run an assertion directly or start the interactive interface:

```bash
python scripts/judge.py \
  --checkpoint checkpoints/cape_mix_v1.pt \
  --context "The deployment completed successfully." \
  --assertion "The deployment failed."
```

Run the frozen challenge, semantic probes, or throughput benchmark:

```bash
python scripts/challenge.py --checkpoint checkpoints/cape_mix_v1.pt
python scripts/run_probes.py --checkpoint checkpoints/cape_mix_v1.pt --strict
python scripts/benchmark.py --checkpoint checkpoints/cape_mix_v1.pt
```

The benchmark measures fan-out at 1, 2, 5, 10, 25, 50, 100, 250, and 1000
assertions and reports median, p95, throughput, token counts, and peak CUDA
memory. Shared-context checkpoints also report context encoding and assertion
processing separately.

The challenge cases in `scripts/challenge.py` are frozen. Reference results
are stored in `benchmarks/`.

## Tests

```bash
python -m pytest -q
```

## Repository layout

- `cape/`: model, inference SDK, dataset, and device utilities
- `scripts/`: data preparation, training, calibration, evaluation, and tools
- `examples/`: SDK examples
- `tests/`: unit tests
- `benchmarks/`: frozen benchmark and challenge results
- `artifacts/`: model metadata and hashes
- `probes/`: semantic probe definitions

## License

CAPE is available under the Apache License 2.0. See `LICENSE`.
