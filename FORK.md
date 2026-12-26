# janas-igpu — fork notes

## What this repository is

`janas-igpu` is an unofficial fork of [Janas-LLM](https://github.com/prabanta-dev/janas) by Maurizio "camauri" Cammalleri. It is maintained by [Harry Chen](https://gitee.com/iamharry) and targets Intel integrated GPUs, principally the Intel Core Ultra 7 155H with Arc Graphics (Meteor Lake, 32 GB shared memory) running Qwen4-35B-A3B (`qwen4exp`).

Parts of the prefill algorithms, data layouts and GPU kernel structure are adapted from [inferzero](https://github.com/rizagp/inferzero) (Apache-2.0, Copyright the inferzero authors). This is not a fork of inferzero; the upstream Janas code remains GPL-3.0-or-later and the combined work stays GPL-3.0-or-later. See [docs/INFERZERO-PORT.md](docs/INFERZERO-PORT.md); the upstream inferzero license and notice are kept in `docs/inferzero/`.

- Upstream base: `e4dd00d` (Release 2026-12-16, corrected)
- Fork repositories: <https://github.com/mobileharry/janas-igpu> and <https://gitee.com/iamharry/janas-igpu>
- Current milestone: R48 candidate on branch `feat/r48-milestone-cleanup`, local tag candidate `r48-r44-13g` (pending user confirmation; previous: `r35-c3-13g-128k` at `cb8d51e`, `r29-c3-13g-128k` at `3e813fa`, `r27-c3-13g-128k` at `161e5d3`, `r26-c3-13g` at `82c940f`)
- Benchmark summary: [BENCHMARKS.md](BENCHMARKS.md)
- Status: experimental. This fork does not replace the upstream defaults or production configuration; model files and compiled binaries are not included.

## Acknowledgements

This fork thanks Maurizio "camauri" Cammalleri for Janas and the [prabanta-dev/janas](https://github.com/prabanta-dev/janas) project, the upstream engine. It also thanks the [inferzero](https://github.com/rizagp/inferzero) authors for the prefill algorithms, data layouts and GPU kernel structure adapted here under Apache-2.0. Upstream copyright and license notices are retained in all adapted files, and the inferzero LICENSE and NOTICE are kept in `docs/inferzero/`. This is an independent fork and is not affiliated with or endorsed by either upstream project.

## R48 milestone (R44-equivalent cleanup release)

R48 keeps the accepted R44 behavior and performance as the final milestone baseline. It first checked the newest inferzero changes, then removed unused experimental paths, aligned style and completed license attribution, documentation and full regression.

- Official practice check: inferzero `moe_rg` is not an option of Janas (`JANAS_MOE_RG` is not registered and has no effect on the R44 binary); other newest inferzero items target B-series/Alchemist, GPU decode, repeated-prefix checkpoints or change output distribution, and none has a 155H/Xe-LPG >3% bit-identical gate. R48 therefore keeps R44 behavior unchanged.
- Cleanup: removed the unused two-pass precise branch, `hc_w8`, `moe_rg`, expert W8 opt-in path and four dead shaders (`q4k_rg.comp`, `q5k_rg.comp`, `iq4xs_w8_decode.comp`, `iq4xs_w8_mmid.comp`); removed old round-tag comments and dead fields while preserving the R44 GPU block prefill, W8 dense and joined-MoE paths.
- Documentation and attribution: README/FORK/INFERZERO-PORT/BENCHMARKS updated, AUTHORS gained the fork and inferzero attribution, and every active inferzero-adapted file has both its GPL SPDX header and the Apache-2.0 port attribution. README/FORK/AUTHORS/INFERZERO-PORT also carry the requested community acknowledgements for both upstreams.
- Three-engine comparison: see `rounds/REPORT-20261226-R48.md` for the same-machine table with Janas official `2026-12-16 / e4dd00d`, inferzero official `2026.12.25.01 / c4276a48` and R48, including CPU usage and memory (startup Commit, gate Commit peak, Available low) rows. Note that inferzero's log reports `moe_rg` spilling 192 bytes per thread on this 155H Windows driver; a faithful whole-tile port remains a separate follow-up, not part of this milestone.
- Validation and benchmark results: see [BENCHMARKS.md](BENCHMARKS.md) and `rounds/REPORT-20261226-R48.md` in the working repository; the R44 launch profile remains `JANAS_CHUNK_PREFILL=1,JANAS_CHUNK_SIZE=512,JANAS_PREFILL_GROUP=64,JANAS_MTP_SAMPLED=1,JANAS_GPU_TOKEN=0,JANAS_GPU_BLOCK=1,JANAS_MOE_JOIN=1` with the H10 UD-IQ4_XS GGUF, 128K context and 13 GiB cache. R48 measured 8K prefill 287.6 tok/s, 2000/110K needle 241.2/185.8 tok/s PASS, 128K temp0 plan/code/prose/edit 26.36/37.00/26.11/29.60 tok/s (geometric 29.47), 6.8K depth median 20.23 tok/s, PPL 4.1364 ± 0.2710, quality 3/3, numerics 4/4, long-numerics 536, fixed-four hashes 4/4 identical to R44, startup/gate Commit peak 18.09/19.99 GB and decode CPU 61.85%.

## R44 milestone (accepted R44 baseline)

R44 is the performance and numerical baseline kept by R48: H10 `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` GGUF direct read with built-in MTP, 128K context, 13 GiB expert cache, GPU block prefill and CPU decode. `JANAS_GPU_TOKEN=0` plus `JANAS_GPU_BLOCK=1` avoids the per-token whole-token retry on shared memory while keeping GPU block prefill.

Measured on the test machine (2026-12-25/26, R44 report):

- 128K temp0 decode plan/code/prose/edit: 28.19 / 37.87 / 25.88 / 33.95 tok/s; four-item geometric mean 31.12 tok/s.
- 8K prefill 275.6 tok/s; 2000 needle 242.8 tok/s PASS; 110K needle 179.1 tok/s PASS.
- Quality 3/3, numerics 4/4, long-numerics 536, fixed four prompts 4/4 identical; PPL 4.1364 ± 0.2710.
- Gate Commit peak 19.63 GB, Available low 4.03 GB, decode CPU average 62.5%.

## R35 milestone

R35 adds non-zero-sampling-aware MTP drafting behind `JANAS_MTP_SAMPLED=1` (default off keeps the R29 path). The draft head's distribution is tempered to form proposal q, verification uses speculative sampling accept `min(1,p/q)` and residual sampling from `max(p-q,0)` while preserving the target sampling distribution; the planner calibration is isolated for sampled sessions. Temperature 0/greedy prompts keep the old path.

Measured on the test machine (2026-12-22, R35 report):

- Saved 满江红 Web default sampling warm runs (12 runs, clean cache, same-day A/B): 21.13 -> 23.42 tok/s (+10.8%; token-weighted 20.22 -> 23.11, +14.3%); acceptance 64.4% -> 75.1%; tokens/pass 1.854 -> 2.079.
- 128K temp0 decode plan/code/prose/edit 27.14/34.78/24.17/31.42 tok/s (edit -0.5%, accepted by user); quality 3/3; fixed four prompts 4/4; 110K needle PASS 191.8 tok/s; peak Commit 20.47 GB.
- 32K default profile decode 27.57/35.09/23.94/33.11 tok/s; quality 3/3; fixed four prompts 4/4; startup Commit 18.08 GB.
- Release: `D:\Work\llm\releases\janas-igpu-v20261222-r35\` with `JANAS_MTP_SAMPLED=1` in `start-qwen4-c3.bat`; milestone `D:\Work\llm\tools\janas-igpu-v20261222-r35\`.

## R29 milestone

Release default profile: 128K context (`--ctx 131072`), 13 GiB logical expert cache (12 GiB Vulkan prefix plus host slots for CPU decode and GPU swap), Qwen4 MTP q8, chunk prefill `JANAS_CHUNK_PREFILL=1,JANAS_CHUNK_SIZE=512,JANAS_PREFILL_GROUP=32`, port 8092, prompt-on auto. R29 adds R28 on-demand host-buffer commit and the R29 single-block GPU tail prefill; the 32K profile remains available with `--ctx 32768`.

Measured on the test machine (2026-12-21, R29 report):

| Item | R29 128K | R29 32K |
|---|---:|---:|
| Prefill 8K / 10K / 30K (tok/s, 3-round median) | 210.0 / 204.8 / 212.4 | 218.2 / 214.9 / 213.4 |
| Decode 512-token plan / code / prose / edit | 27.15 / 34.61 / 23.55 / 31.57 | 25.93 / 34.20 / 23.26 / 32.81 |
| 2412-token Web first prompt | 22.33 s (-16.8% vs R28) | — |
| 110K needle | 192.6 tok/s, PASS (`BLUE-42-KIRIN`) | — |
| Startup Commit / peak Commit (GB) | 19.04 / 20.85 | 18.08 / 19.26 |
| Quality S1 / S5 / E2E | 3/3 PASS | 3/3 PASS |
| Fixed four prompts | 4/4 identical | 4/4 identical |
| PPL CPU / GPU token | 4.1388 / 4.1314 | — |

The 128K profile needs about 4 GB free physical memory on a 32 GB shared-memory machine. Windows release: `start-qwen4-c3.bat` (pure batch, default 128K); the test-machine path was `D:\Work\llm\start-qwen4-chunk-prefill-128k.bat` pointing at the release directory.

## R26 milestone

The R26 configuration keeps the upstream 32K context and 13 GiB expert cache while running `qwen4exp` prompts through the GPU whole-token chunk path:

- Context: `--ctx 32768`
- Expert cache: `--cache 13`
- MTP block: Qwen4 MTP q8
- Runtime environment: `JANAS_CHUNK_PREFILL=1`, `JANAS_CHUNK_SIZE=512`, `JANAS_PREFILL_GROUP=32`
- MTP expert arena is imported by default (`JANAS_GPU_MTP_ARENA=0` disables it); the output head is computed on the CPU and the per-layer token embedding hole is not committed.

Measured on the test machine (2026-12-20, R26 report):

| Item | R26 result |
|---|---:|
| Prefill 8K / 10K / 30K (3-round median, server `input_seconds`) | 214.0 / 213.1 / 209.2 tok/s |
| Decode 512-token plan / code / prose / edit | 24.15 / 32.60 / 22.76 / 32.07 tok/s |
| Same-day upstream C1 13 GiB decode plan / code / prose / edit | 24.20 / 32.60 / 22.78 / 28.70 tok/s |
| Private commit peak / Available low | 19.81 GB / 4.91 GB |
| Quality gate S1 / S5 / E2E | 3/3 pass |
| Fixed four prompts | 4/4 identical to CPU reference |
| PPL (CPU fallback / GPU token path) | 4.1821 / 4.1550 vs baseline 4.1499 |
| First 967-token prompt | 6.15 s on GPU vs 15.59 s CPU fallback |
| First 8K prompt | 39.00 s |

The 8K readout was about 1.8% below the relaxed 218 tok/s gate on that day due to machine/thermal variation; see the experiment notes below. These numbers are local measurements, not guarantees for other hardware, drivers or model files.

## R27 milestone

The R27 configuration keeps the 32K default unchanged and adds an explicit 128K profile (`--ctx 131072`) with the same 13 GiB logical expert cache: the first 12 GiB is imported into Vulkan and the remaining 607 slots stay host-only for CPU decode and swap into the GPU-visible prefix when the whole-token GPU path needs them. MTP expert arena remains imported by default, token buffer is 499 MiB with nb 512, and no precision-reduction mode is enabled.

- Default 32K: `start-qwen4-chunk-prefill.ps1`, `--ctx 32768 --cache 13`, runtime env `JANAS_CHUNK_PREFILL=1,JANAS_CHUNK_SIZE=512,JANAS_PREFILL_GROUP=32`
- Explicit 128K: `start-qwen4-chunk-prefill-128k.ps1` (or `start-qwen4-chunk-prefill-128k.bat`), `--ctx 131072 --cache 13`, same runtime env
- MTP block: Qwen4 MTP q8 (`qwen4-35b-a3b-gq4km-mtp-q8.jns`)
- Experimental switches removed and long-context/prefix policy centralized for style alignment with upstream; see the milestone release notes for details.

Measured on the test machine (2026-12-21, cleaned R27 build):

| Item | 32K default | 128K explicit |
|---|---:|---:|
| Prefill 8K / 10K / 30K (3-round median, server `input_seconds`) | 211.4 / 214.3 / 214.6 tok/s | 209.3 / 212.7 / 213.7 tok/s |
| Decode 512-token plan / code / prose / edit | 27.70 / 35.86 / 22.79 / 28.77 tok/s | 26.92 / 34.55 / 23.30 / 32.84 tok/s |
| Private commit peak / Available low | 19.13 GB / 4.02 GB | 20.84 GB / 2.74 GB |
| Quality gate S1 / S5 / E2E | 3/3 pass | 3/3 pass |
| Fixed four prompts | 4/4 identical to CPU reference | 4/4 identical to CPU reference |
| PPL | — | 4.1863 CPU / 4.1493 GPU token vs baseline 4.1499 |
| 110K needle | — | 107,318 tokens, 192.6 tok/s, PASS |
| First 120K prompt | — | 117,037 tokens, 621.52 s, 188.3 tok/s |

The 128K profile needs about 4 GB free physical memory headroom on a 32 GB shared-memory machine; background programs can push Available below the 2 GB fuse. These numbers are local measurements, not guarantees for other hardware, drivers or model files.

## Changes relative to upstream `e4dd00d`

The fork branch contains the following changes on top of upstream, ending at the R48 milestone candidate:

- GPU whole-token support for qwen4exp stream-mix weights in mixed BF16 and Q8_0 formats.
- Env-gated f32 precise stream-mix activations and two-pass Q8_K activation quantization for precise HC mixes and routed/shared experts.
- Layer-major GPU chunk prefill for qwen4exp prompts, with chunk/group controls (`JANAS_CHUNK_PREFILL`, `JANAS_CHUNK_SIZE`, `JANAS_PREFILL_GROUP`).
- GPU MTP prompt path and MTP expert arena import.
- R26 memory containment for the 13 GiB expert cache: independent GPU chunk sizing, 64-token CPU block scratch, exclusion of token embedding/output weights from GPU import, virtual-only PLE hole, direct expert-table mapping and reduced HC barriers/parallel fix.
- R27 explicit 128K profile: shared-host expert cache prefix (12 GiB imported, 607 host slots with GPU swap), indexer raw-key ring, shared `o_ixsc` scratch, 128K payload gating, no token-buffer silent step-down; experimental env switches removed and long-context/prefix policy centralized for style alignment with upstream.
- Fork `--think-force` server additions were removed during R27 style cleanup; `--think` remains upstream behavior.
- R28: on-demand commit of 128K host buffers (`seq0.ix_raw`, attention partials), startup Commit 19.86 -> 19.04 GB.
- R29: single-block GPU tail prefill after a full 2048-token GPU group (`pos0 >= group_max`), 2412-token Web prompt 26.84 -> 22.33 s; short prompts keep the CPU path.
- R35: opt-in (`JANAS_MTP_SAMPLED=1`) sampled MTP draft proposal with tempered q and exact speculative accept/residual verification, planner calibration isolated for sampled sessions; default off keeps upstream-like R29 behavior.
- R40/R41: inferzero-derived QSA score/select, HC upmix, IQ4_XS wide expert tiles, Q6_K HC up GGUF conversion and W8 dense Q8_0/Q5_K/Q4_K GEMM paths.
- R42: whole-group GPU chunk prefill, joined MoE workspace, expert read overlap and parallel MoE plan.
- R43: inferzero-derived `attn_q8` prompt attention, fused `gdn_conv`, Q5_K W8 dense GEMM, QSA Q8_0 concatenated Q|K load, HC normalization/upmix improvements and default single-pass precise path; failed opt-in experiments were reverted before R44.
- R44: `JANAS_GPU_BLOCK=1` alone overrides calibrated CPU-alone prompt blocks while keeping `JANAS_GPU_TOKEN=0`; H10 UD-IQ4_XS GGUF baseline accepted.
- R48: removed unused two-pass precise, `hc_w8`, `moe_rg`, expert W8 branches and four dead shaders; cleaned round-tag comments and fields; completed inferzero attribution and R48/R44 documentation. Behavior, precision and performance remain equivalent to R44.

## Build and run

Build with the upstream instructions (`build.sh` with a C compiler, glslangValidator and Vulkan headers, or `build.bat` on Windows). The fork does not ship model files; Qwen4-35B-A3B `.jns` and MTP `.jns` files remain subject to their own model licences.

A representative R26 launch on the test machine used:

```powershell
$env:JANAS_CHUNK_PREFILL = '1'
$env:JANAS_CHUNK_SIZE = '512'
$env:JANAS_PREFILL_GROUP = '32'
janas-server qwen4-35b-a3b-gq4km.jns --ctx 32768 --cache 13 --mtp qwen4-35b-a3b-gq4km-mtp-q8.jns --name qwen4-35b --port 8092 --prompt-on auto
```

(Replace the executable/model paths with those built and converted on your machine.)

## Licence and attribution

Janas is Copyright © 2026 Maurizio "camauri" Cammalleri and is licensed under the GNU General Public License, version 3 or later. This fork keeps the upstream `LICENSE`, source SPDX headers and third-party licence notices; modifications are by Harry Chen under the same licence. See upstream [LICENSE](LICENSE) and [README.md](README.md).
