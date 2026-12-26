# janas-igpu benchmark summary (R48 / R44)

This document records the local benchmark and regression results for the R48 milestone, which keeps the accepted R44 behavior and performance equivalent, followed by historical R29/R27 results. It is a local report for this fork, not an official Janas hardware-report table. The official `janas-bench` tool remains the format to use when reporting a machine to upstream Janas.

## R48 / R44 build and environment

- R48 source: `feat/r48-milestone-cleanup` (based on R44 `d272301`; local milestone commit and tag `r48-r44-13g` recorded in `rounds/REPORT-20261226-R48.md`); upstream base `e4dd00d` (Release 2026-12-16, corrected).
- inferzero reference for the R48 audit: release `2026.12.25.01`, tag `c4276a48`, source HEAD `91b0ec67` (license/notice in `docs/inferzero/`; port notes in `docs/INFERZERO-PORT.md`).
- Machine: Intel Core Ultra 7 155H (6 P-cores / 8 E-cores / 2 LP-E cores, 16 cores / 22 threads), Intel Arc integrated GPU (driver 101.9261), Vulkan 1.4.364, 32 GB shared memory, Windows 11.
- Model: `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` GGUF direct read with built-in MTP (H10), 128K context, 13 GiB expert cache.
- Runtime env: `JANAS_CHUNK_PREFILL=1,JANAS_CHUNK_SIZE=512,JANAS_PREFILL_GROUP=64,JANAS_MTP_SAMPLED=1,JANAS_GPU_TOKEN=0,JANAS_GPU_BLOCK=1,JANAS_MOE_JOIN=1`; calibration cache `janas-igpu-r43-mjh-cal` (`tuned=2 / hardware=same`).
- Protocol: `usage.janas.input_seconds` for prefill, 512-token decode tests (`plan` / `code` / `prose` / `edit`; temp0, thinking off), 3-round medians where applicable, no `--fast` or precision reduction.

## R48 results

| Item | R48 | R44 baseline | Note |
|---|---:|---:|---|
| Prefill 8K (tok/s) | 287.6 | 275.6 | 3-round median 263.0 / 290.1 / 287.6; single-day A/B in R48 report |
| 2000 needle (tok/s) | 241.2 PASS | 242.8 PASS | `r48-gate` |
| 110K needle (tok/s) | 185.8 PASS | 179.1 PASS | `r48-gate` |
| 128K temp0 plan / code / prose / edit (tok/s) | 26.36 / 37.00 / 26.11 / 29.60 | 28.19 / 37.87 / 25.88 / 33.95 | warm r2; same-day A/B in R48 report |
| 128K temp0 four-prompt geometric (tok/s) | 29.47 | 31.12 | warm r2; same-day R44/R48 A/B delta +8.4% |
| 6.8K depth median (tok/s) | 20.23 | 20.48 | 19.21 / 20.25 / 20.23 |
| PPL | 4.1364 ± 0.2710 | 4.1364 ± 0.2710 | 10 × 256 chunks, 1270 tokens scored |
| Quality S1 / S5 / E2E | 3/3 PASS | 3/3 PASS | quality gate |
| Numerics | 4/4 | 4/4 | math / code / prose / zh |
| Long-numerics answer | 536 | 536 | 669-token prompt |
| Fixed four temp0 prompt hashes | 4/4 identical to R44 | 4/4 identical | `6bb24382` / `1089354e` / `fe011815` / `cf856d7d` |
| Startup / gate Commit peak / Available low (GB) | 18.09 / 19.99 / 3.60 | 18.09 / 19.63 / 4.03 | fuse sampler; gate included 110K needle, after-needle 19.62 / 4.01 |
| Decode CPU average (%) | 61.85 | 62.5 | r2 warm short prompts |

R48 removed unused two-pass precise / `hc_w8` / `moe_rg` / expert W8 paths and four dead shaders, corrected inferzero attribution and R48/R44 docs, and added the community acknowledgements requested for both upstream projects. See `rounds/REPORT-20261226-R48.md` in the working repository for raw commands, official-engine comparison and full regression details.

## R29 build and environment (historical)

- Source commit: `666e9d0` (R28+R29: lazy host commit and tail single-block GPU prefill), tag `r29-c3-13g-128k`
- Upstream base: `e4dd00d` (Release 2026-12-16, corrected)
- `janas-server.exe` SHA-256: `29F4D788A146DE131EBC3CE57FC3280E8CAB96371032D406918851D37B4453B2`
- `janas-perf.exe` SHA-256: `E75B1189C00762D4DE2CE4F5C6C8C5BF171E0FB3085AA2BD155DACE5E0ABDB48`
- Machine: Intel Core Ultra 7 155H (6 P-cores / 8 E-cores / 2 LP-E cores, 16 cores / 22 threads), Intel Arc integrated GPU, 32 GB shared memory, Windows 11.
- Model: `qwen4-35b-a3b-gq4km.jns` + `qwen4-35b-a3b-gq4km-mtp-q8.jns`.
- Protocol: server `usage.janas.input_seconds` for prefill, 512-token decode tests (`plan` / `code` / `prose` / `edit`), 3-round medians, `--cache 13`, no `--fast` and no precision reduction.

## R29 results

| Item | R29 128K | R29 32K | Upstream C1 32K (R22) |
|---|---:|---:|---:|
| Prefill 8K / 10K / 30K (tok/s) | 210.0 / 204.8 / 212.4 | 218.2 / 214.9 / 213.4 | 99.1 / 97.3 / 82.5 |
| Decode plan / code / prose / edit (tok/s) | 27.15 / 34.61 / 23.55 / 31.57 | 25.93 / 34.20 / 23.26 / 32.81 | 25.91 / 31.83 / 23.96 / 34.28 |
| 2412-token Web first prompt | 22.33 s (-16.8% vs R28) | — | — |
| 110K needle | 192.6 tok/s, PASS | — | — |
| Quality S1 / S5 / E2E | 3/3 PASS | 3/3 PASS | 3/3 PASS |
| Fixed four prompts | 4/4 identical | 4/4 identical | — |
| Startup Commit / peak Commit (GB) | 19.04 / 20.85 | 18.08 / 19.26 | 29.14 avg / 29.34 peak |
| PPL CPU / GPU token | 4.1388 / 4.1314 | — | — |
| 110K decode depth (tok/s) | 14.45 (avg of 2 cached rounds) | — | — |

## R27 build and environment

- Source tag: `r27-c3-13g-128k` (code commit `f279403`, documentation commit `161e5d3`)
- Upstream base: `e4dd00d` (Release 2026-12-16, corrected)
- Build: `./build.sh release build` (MinGW-w64 w64devkit + Vulkan SDK)
- `janas-server.exe` SHA-256: `146e23831bf3c8c2a08c89607547606befd9ada7ea265c528c96c65c838adf7f`
- `janas-perf.exe` SHA-256: `65b86943dde7b3ebc58d58d91bc6fc70dd9c700522165cd5da340603567ca762`
- Machine: Intel Core Ultra 7 155H (6 P-cores / 8 E-cores / 2 LP-E cores, 16 cores / 22 threads), Intel Arc integrated GPU, 32 GB shared memory, Windows 11.
- Model: `qwen4-35b-a3b-gq4km.jns` + `qwen4-35b-a3b-gq4km-mtp-q8.jns`.
- Measurement protocol: server `usage.janas.input_seconds` for prefill, 512-token decode tests (`plan` / `code` / `prose` / `edit`), 3-round medians, same-day clean build. No `--fast`, no weight/activation/attention precision reduction.

## R27 results

| Item | 32K default | 128K explicit |
|---|---:|---:|
| Prefill 8K (tok/s, 3-round median) | 211.4 | 209.3 |
| Prefill 10K (tok/s, 3-round median) | 214.3 | 212.7 |
| Prefill 30K (tok/s, 3-round median) | 214.6 | 213.7 |
| Decode plan (tok/s, 512 tokens) | 27.70 | 26.92 |
| Decode code (tok/s, 512 tokens) | 35.86 | 34.55 |
| Decode prose (tok/s, 512 tokens) | 22.79 | 23.30 |
| Decode edit (tok/s, 512 tokens) | 28.77 | 32.84 |
| Quality gate S1 / S5 / E2E | 3/3 PASS | 3/3 PASS |
| Fixed 4 prompts vs CPU reference | 4/4 identical | 4/4 identical |
| Private commit peak (GB) | 19.13 | 20.84 |
| Available physical memory low (GB) | 4.02 | 2.74 |
| 110K needle | — | 107,318 tokens, 192.6 tok/s, PASS (`BLUE-42-KIRIN`) |
| Token buffer / block | 515 MiB / 512 | 499 MiB / 512 |
| Expert arena | 13 GiB cache | 12 GiB GPU prefix + 607 shared-host slots |

Measured on the cleaned R27 build; the full performance suite was run on the equivalent build before extracting two already tested long-context helpers, and the final commit passed 15/15 unit tests plus 32K/128K smoke.

## First-prompt and long-context timings (128K explicit unless noted)

| Target / prompt | Prompt tokens | input_seconds | Wall | tok/s |
|---|---:|---:|---:|---:|
| 2171 first prompt | 2,141 | 12.90 | 13.02 s | 166.0 |
| 8K first prompt | 8,030 | 38.95 | 39.10 s | 206.2 |
| 64K first prompt | 63,918 | 321.33 | 321.93 s | 198.9 |
| 120K first prompt | 117,037 | 621.52 | 622.42 s | 188.3 |
| 24K first prompt, 32K | 23,983 | 112.84 | 113.13 s | 212.5 |
| 24K first prompt, 128K | 23,984 | 112.74 | 112.93 s | 212.7 |

## Perplexity and tests

| Item | Result | Note |
|---|---:|---|
| PPL, CPU path (10 × 256) | 4.1863 | +0.88% vs R25 baseline 4.1499 |
| PPL, GPU token path (10 × 256) | 4.1493 | -0.01% vs R25 baseline 4.1499 |
| Unit tests | 15/15 rc=0 | 13 R27 tests including `test_hc_mix`, new `test_long_ctx` (18 checks), and official `test_server_request` |
| Startup log warnings | 0 | No `not a variable of Janas` warnings in the cleaned build |
| Server `--help` | PASS | `--think` retained; `--think-force` not exposed |

## Scope and limitations

- All results above are from one Windows machine (Core Ultra 7 155H). They are not guarantees for other CPUs, GPUs, drivers, memory sizes or model files.
- The 128K profile needs about 4 GB of free physical memory on a 32 GB shared-memory machine; background programs can push Available below the 2 GB fuse.
- This is a fork-specific report. Full upstream `./build.sh release test` / `asan test` / tsan and `clang-format` checks have not been re-run for this fork report; the 15 unit tests listed above are targeted regression tests.
- R26 baseline for comparison (2026-12-20): prefill 8K/10K/30K = 214.0 / 213.1 / 209.2 tok/s; decode plan/code/prose/edit = 24.15 / 32.60 / 22.76 / 32.07 tok/s.
- A second-machine report on Core Ultra 7 255H showed a calibration result that selected CPU-only blocks on that machine; that report is not part of the validated R27 baseline.
