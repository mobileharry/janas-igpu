# Janas-iGPU benchmarks

These are local numbers from my Core Ultra 7 155H laptop (Arc iGPU, 32 GB shared memory, Windows 11), not an upstream janas-bench report.

## Janas-iGPU R64 setup

- Upstream base: `e4dd00d` (Release 2026-12-16, corrected). Janas-iGPU R64 commits `4846a08`, `5ff8c6f`, `5c0a864`, `20cf553`, plus release docs; tag `r64-13g`.
- Hardware/software: Intel Core Ultra 7 155H (16C/22T), Intel Arc iGPU, 32 GB shared memory, Windows 11 build 26300, Intel graphics driver 32.0.101.9261; w64devkit GCC 16.2.0, Vulkan SDK glslang 16.7.0, Python 3.14.3.
- Model: `qwen4-r61-bsq.gguf` + `qwen4-r61-bsq.drafthead` (BSQ4Dense dense/output, source IQ4_XS/Q4_K routed experts, source indexer q/k, built-in MTP), GGUF direct read; 128K context, 13 GiB expert cache. Both files come from the official Unsloth `Qwen4-35B-A3B-UD-IQ4_XS` two-shard GGUF and the release's self-made `model-tools\` (`repack_qwen4.exe`, `make_r61_hybrid.py`, `make_draft_head.exe`, `make_draft_vocab.exe`, `draft-vocab-cjk23803.txt`); they are not arbitrary-GGUF drop-ins. The 31.5 GB GGUF is not in the repo/release and must be generated; the tested 26 MB `.drafthead` is shipped in the release `models\`. Source hashes, exact commands and expected hashes: [docs/MODEL-GENERATION.md](docs/MODEL-GENERATION.md).
- Environment preparation (downloadable parts are not bundled; get them yourself): w64devkit GCC 16.2.0 / MinGW-w64 (`https://github.com/skeeto/w64devkit/releases`), Vulkan SDK `glslangValidator` 16.7.0 (`https://vulkan.lunarg.com/sdk/home`, standalone glslang `https://github.com/KhronosGroup/glslang/releases`), Git for Windows / MSYS bash (`https://git-scm.com/download/win`), Windows PowerShell 5.1 (in Windows), Python 3.14.3 (`https://www.python.org/downloads/windows/`, merge/regression scripts only; server does not need Python), source model `https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF` / mirror `https://hf-mirror.com/unsloth/Qwen4-35B-A3B-GGUF`. Runtime env `JANAS_CHUNK_PREFILL=1,JANAS_CHUNK_SIZE=512,JANAS_PREFILL_GROUP=64,JANAS_MTP_SAMPLED=1,JANAS_GPU_TOKEN=0,JANAS_GPU_BLOCK=1,JANAS_MOE_JOIN=1,JANAS_TUNE=0,JANAS_BLOCK_THREADS=19`; calibration cache `janas-igpu-r43-mjh-cal` (`tuned=2 / hardware=same`, no `keep-*` KV cache); ~95 GB free disk while generating the model, ~35 GB for running.
- Method: `usage.janas.input_seconds` for prefill, 512-token temp0 thinking-off prompts for decode, warm r2 for short prompts, 3-round medians where noted, no `--fast` and no precision reduction. Janas-iGPU R64 startup waits for the saved expert cache before the port opens.

## Janas-iGPU R64 numbers

| Item | Janas-iGPU R64 | R62 baseline | Notes |
|---|---:|---:|---|
| Prefill 8K (tok/s) | 304.5 | 318.1 | three rounds 276.0 / 305.5 / 304.5, `usage.janas.input_seconds` |
| 2000 needle (tok/s) | 233.3 | 242.9 | PASS |
| 110K needle (tok/s) | 187.0 | 203.3 | PASS |
| 128K temp0 plan / code / prose / edit (tok/s) | 33.53 / 50.87 / 34.86 / 41.62 | 37.41 / 52.07 / 35.82 / 43.12 | warm r2 |
| 128K temp0 four-prompt geometric mean (tok/s) | 39.66 | 41.65 | warm r2 |
| 6.8K depth median (tok/s) | 32.45 | 33.25 | three rounds 20.47 / 32.45 / 33.40 |
| 满江红 temp0 warm median (tok/s) | 36.13 | 34.60 | 2413-token Web prompt; output 181 / accepted 92 / drafted 138 |
| PPL | 4.4012 ± 0.3005 | 4.4012 ± 0.3005 | 10 × 256 chunks, 1270 tokens scored |
| Quality S1 / S5 / E2E | 3/3 | 3/3 | PASS |
| Numerics | 4/4 | 4/4 | math / code / prose / zh |
| Long-numerics answer | 536 | 536 | 669-token prompt |
| Fixed four temp0 prompt hashes | 4/4 | 4/4 | `a9edd3e8` / `329c728c` / `1ecaef4b` / `032804b4` |
| Startup Commit (GB) | 17.47 | 17.47 | post-preload snapshot |
| Gate Commit peak / Available low (GB) | 19.77 / 4.14 | 19.77 / 4.14 | 10s sampling; known ~20.54 GB keep-disk transient returns to ~19.1 GB |
| Decode CPU average (%) | 83.9 | 84.3 | short-prompt r2 `cpu_pct_total_est` mean |

Janas-iGPU R64 fixed missing env-name entries (`JANAS_PREFETCH_DECODE`, `JANAS_MTP_BATCH_FULL`) found by `test_words`; all runnable `test_*` pass. The Janas-iGPU R64 three-way comparison with Janas official `2026-12-16 / e4dd00d` and inferzero official `2026.12.25.01 / c4276a48` is in [README.md](README.md). The 20.54 GB transient is keep-disk's 1.43 GiB state copy; see `rounds\REPORT-20261228-R64.md` and `results\r64-peaktest-mem-fine.csv`.

## R48 / R44 setup and numbers

R48 used the H10 `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` GGUF (IQ4_XS dense/output, PPL 4.1364) with 128K context, 13 GiB expert cache and `JANAS_CHUNK_PREFILL=1,JANAS_CHUNK_SIZE=512,JANAS_PREFILL_GROUP=64,JANAS_MTP_SAMPLED=1,JANAS_GPU_TOKEN=0,JANAS_GPU_BLOCK=1,JANAS_MOE_JOIN=1`.

| Item | R48 | R44 baseline | Notes |
|---|---:|---:|---|
| Prefill 8K (tok/s) | 287.6 | 275.6 | three rounds 263.0 / 290.1 / 287.6 |
| 2000 needle (tok/s) | 241.2 | 242.8 | PASS |
| 110K needle (tok/s) | 185.8 | 179.1 | PASS |
| 128K temp0 plan / code / prose / edit (tok/s) | 26.36 / 37.00 / 26.11 / 29.60 | 28.19 / 37.87 / 25.88 / 33.95 | warm r2 |
| 128K temp0 four-prompt geometric mean (tok/s) | 29.47 | 31.12 | warm r2 |
| 6.8K depth median (tok/s) | 20.23 | 20.48 | 19.21 / 20.25 / 20.23 |
| PPL | 4.1364 ± 0.2710 | 4.1364 ± 0.2710 | 10 × 256 chunks |
| Quality S1 / S5 / E2E | 3/3 | 3/3 | PASS |
| Numerics | 4/4 | 4/4 | math / code / prose / zh |
| Long-numerics answer | 536 | 536 | 669-token prompt |
| Fixed four temp0 prompt hashes | 4/4 identical to R44 | 4/4 identical | `6bb24382` / `1089354e` / `fe011815` / `cf856d7d` |
| Startup / gate Commit peak / Available low (GB) | 18.09 / 19.99 / 3.60 | 18.09 / 19.63 / 4.03 | gate peak includes 110K needle |
| Decode CPU average (%) | 61.85 | 62.5 | r2 warm short prompts |

The R48 report is `rounds\REPORT-20261226-R48.md`; older milestones (R29/R27/R26) remain in that report and in archived releases.
