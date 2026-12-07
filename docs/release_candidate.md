# Six-layer judge release candidate

Source checkout at review: `dc7cee7452048064ba3ad1cec39f870f6cbaa45e`,
confirmed as the GitHub remote HEAD before the release changes were applied.
No model was retrained. The default
handoff citation ranker is BM25; neural promotion remains opt-in.

## Local assets

Staged in `/home/kenny/cape-release-assets/`:

| File | SHA-256 |
| --- | --- |
| `cape_ai-0.1.0-py3-none-any.whl` | `186a460a529c06d45791777cc53c77637a77097777700c4fba6f757ab8a95674` |
| `cape_mix_v1.pt` | `fe46980cd48720d05e6b523075961c30ff260c659d921ba04c22457817d63057` |
| `cape_mix_v1_fp32.onnx` | `ced3a44718d10c642b2a1e4f8f6a4ce8d4022f8ae4b75f914a59955faa598459` |
| `cape_mix_v1_fp32.json` | `8217f36176614bf0d89b34dbe590f5d73a0f8054b8ad365f61ab05ca4cd32e57` |
| `tokenizer.tar.gz` | `4d62b8ccca23cf4d2d68671d9494e143d104fd8eea62585336d1d8f022d14d46` |
| `recorded_test_session.json` | `663800dcd068c7f7602771bdcd15da18aa29515f6d69a8ee53d3e2e40616bf34` |
| `release-runtime.txt` | `c60808765d6b97366cefbc41f9ed93061251d0385846515004fc4b55d8de8e1d` |
| `shell.nix` | `15adb4ff11e1e89037e5ec7b762d2613ac80f8cab12a096d0128e6330fc6a868` |

`SHA256SUMS` in the same directory verifies all eight. The ONNX metadata keeps
the original model hash, the 256-token input budget, and temperature calibration.
The tokenizer archive holds `config.json`, `tokenizer_config.json`, and
`spm.model` from `microsoft/deberta-v3-small` revision
`a36c739020e01763fe789b4b85e2df55d6180012`. Checkpoint loading builds
the encoder from the local config and then loads the trained CAPE weights; it
does not fetch unused pretrained weights.

The release uses tag `cape-judge-v1-rc1` on the tested source commit. Upload
the eight files above plus `SHA256SUMS` to a draft pre-release, verify its
assets, and publish the pre-release.

The frozen private 856-pair replay bundle is kept under ignored `evaluation/`
for local review and is not a public asset.

## Recorded test example

The clean checkout ran exactly
`.venv/bin/python -m pytest -q tests/test_release_example.py::test_selected_operation`,
which exited 0 and printed `1 passed in 0.01s`. The saved session labels the
working tree as a local release candidate; it does not claim a clean source
revision. The ONNX judge returned `0.915624` for “The selected test passed.”
and `0.016821` for “The whole suite passed.” The recorder check supports the
selected test and leaves the whole-suite claim open because the command covered
one selected test. The installed `cape-verify-handoff` command displays the original claim,
source line, and owning command.

## Timing

| Hardware and backend | Process-cold load | Model load after imports | Warm judge p50 / p95 | Full claim p50 / p95 |
| --- | ---: | ---: | ---: | ---: |
| Ryzen 5 2600X, ONNX FP32, 6 threads, 62 tokens | 5.80 s | 3.13 s | 37.77 / 39.05 ms | — |
| Ryzen 5 2600X, ONNX FP32, 6 threads, 107 tokens | 5.80 s | 3.13 s | 59.37 / 66.32 ms | 3402 / 3448 ms, 54 candidates |
| Ryzen 5 2600X, ONNX FP32, 6 threads, 205 tokens | 5.80 s | 3.13 s | 117.97 / 134.13 ms | — |
| RTX 4090, eager FP32, 95 tokens | — | 2.01 s | 7.75 / 8.18 ms | 35.70 / 45.96 ms, 48–68 candidates |

CPU: Python 3.11.15, torch 2.15.0+cpu, transformers 5.27.0,
onnxruntime 1.32.0, 30 warm repeats per length and five claim repeats.
The CPU load average rose from 1.83 before measurement to 4.32 at the end.
The process-cold number (5.804 s, first judgment at 5.855 s) came from the
minimal runtime environment and includes imports and model load. The separate
model-load number starts after imports in the development environment's
107-token benchmark process. File-system cache was not cleared.
The earlier 76.20 / 80.31 ms 107-token figure used another run and load
condition, so this table does not establish an optimization gain over it.

GPU: PyTorch 2.14.1+cu132, six CPU threads, FP32 with TF32 allowed. Cold load
starts after imports. Thirty warm single-judge repeats and 45 claim timings
were recorded on the frozen 856-pair replay. No current GPU is available for
this release check; the row comes from the preserved Vast.ai result JSON.
FP32 had no threshold flips or top-three citation changes versus the CPU
reference on those 856 pairs. The four-layer student is experimental and is
not included in the release assets.

The private replay remains at `evaluation/handoff_gpu_replay.json` in this
checkout. To reproduce local timings with the same 856 pairs:

```bash
env -u TMP -u TMPDIR -u TEMP nix-shell --run '.venv/bin/python -m scripts.benchmark_release_judge --bundle evaluation/handoff_gpu_replay.json --backend onnx --threads 6'
python -m scripts.benchmark_handoff_gpu_replay --bundle evaluation/handoff_gpu_replay.json --checkpoint checkpoints/cape_mix_v1.pt --output evaluation/release_gpu_replay.json
```

Run the second command in a CUDA-enabled environment. It rejects unavailable
CUDA and checks the checkpoint and passage hashes before scoring.

## Outside-developer audit

The working checkout collected 107 tests and the final RC collected 82.
The node-ID intersection has 70 shared, 37 working-only, and 12 RC-only IDs.
Eight handoff verifier tests were copied
unchanged into `tests/test_handoff_regressions.py`; four tests exercise the new
release example. The initial RC had 53 tests, and 29 omitted checks for shipped
behavior were added and passed. The 29 functional omissions left out are:

| Feature not included in this judge release | Omitted tests |
| --- | ---: |
| Handoff comparison/learning/frozen evaluation data | 10 |
| Public-data research converters | 10 |
| Four-layer student training and selection | 5 |
| Typed workflow data generation | 4 |

The added shipped-behavior tests cover checkpoint compatibility and pair
batching (2), operation provenance and scope (7), handoff decisions (8),
citations and retrieval (10), and the GPU replay validator (2). A targeted
run of these files passed `33` tests including existing compatibility tests.

For the wheel audit, a local HTTP server served the exact staged filenames.
They were downloaded to `/home/kenny/cape-release-outside`, outside both
checkouts, and all eight checksums passed. A fresh NixOS virtual environment
installed the wheel with its ONNX extra; `pip check` found no broken
requirements. With an empty `HF_HOME`, `HF_HUB_OFFLINE=1`, and
`TRANSFORMERS_OFFLINE=1`, the installed package path was inside that virtual
environment, the model loaded from the downloaded files, and the scores were:

```text
selected: 0.915624
suite: 0.016821
```

The installed `cape-verify-handoff` command replayed the downloaded session:
the selected test was supported, the suite claim remained insufficient, and
`pytest-targeted-1:2` resolved to `1 passed in 0.01s` under its recorded
targeted pytest command. No runtime dependency on the source checkout,
editable install, model hub, or undeclared local file was observed.

## Verification

From the clean checkout in a fresh NixOS virtual environment:

```text
................................................                         [100%]
82 passed in 5.67s
```

The asset manifest passed, and both ONNX and eager CPU loaded with Hugging Face
offline mode enabled and returned the same two example scores. On frozen
62-, 107-, and 205-token pairs, their absolute probability differences were
`0.00000003`, `0.00000014`, and `0.00000060`, respectively.

The README download block uses `set -euo pipefail`. With one asset corrupted,
checksum verification exited 1 and the simulated extraction, installation,
and inference steps did not run.
