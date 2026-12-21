# janas-igpu R29 benchmark summary

This document records the benchmark and regression results measured for the R29 milestone (R27 results are kept below). It is a local report for this fork, not an official Janas hardware-report table. The official `janas-bench` tool remains the format to use when reporting a machine to upstream Janas.

## R29 build and environment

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
