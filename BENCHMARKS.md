# janas-igpu benchmarks

These are local numbers from my Core Ultra 7 155H laptop (Arc iGPU, 32 GB shared memory, Windows 11), not an upstream janas-bench report.

## R48 / R44 setup

- Upstream base: `e4dd00d` (Release 2026-12-16); R48 commit `36cd0cc` on branch `feat/r48-milestone-cleanup`, based on R44 `d272301`.
- Model: `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` GGUF direct read with built-in MTP; 128K context, 13 GiB expert cache.
- Environment: `JANAS_CHUNK_PREFILL=1,JANAS_CHUNK_SIZE=512,JANAS_PREFILL_GROUP=64,JANAS_MTP_SAMPLED=1,JANAS_GPU_TOKEN=0,JANAS_GPU_BLOCK=1,JANAS_MOE_JOIN=1`; calibration cache `janas-igpu-r43-mjh-cal` (`tuned=2 / hardware=same`).
- Method: `usage.janas.input_seconds` for prefill, 512-token temp0 thinking-off prompts for decode, 3-round medians where noted, no `--fast` and no precision reduction.

## R48 numbers

| Item | R48 | R44 baseline | Notes |
|---|---:|---:|---|
| Prefill 8K (tok/s) | 287.6 | 275.6 | three rounds 263.0 / 290.1 / 287.6; R48 vs R44 final binary same day 287.6 vs 281.6 |
| 2000 needle (tok/s) | 241.2 | 242.8 | PASS |
| 110K needle (tok/s) | 185.8 | 179.1 | PASS |
| 128K temp0 plan / code / prose / edit (tok/s) | 26.36 / 37.00 / 26.11 / 29.60 | 28.19 / 37.87 / 25.88 / 33.95 | warm r2; same-day A/B notes in the R48 report |
| 128K temp0 four-prompt geometric mean (tok/s) | 29.47 | 31.12 | warm r2 |
| 6.8K depth median (tok/s) | 20.23 | 20.48 | 19.21 / 20.25 / 20.23 |
| PPL | 4.1364 ± 0.2710 | 4.1364 ± 0.2710 | 10 × 256 chunks, 1270 tokens scored |
| Quality S1 / S5 / E2E | 3/3 | 3/3 | PASS |
| Numerics | 4/4 | 4/4 | math / code / prose / zh |
| Long-numerics answer | 536 | 536 | 669-token prompt |
| Fixed four temp0 prompt hashes | 4/4 identical to R44 | 4/4 identical | `6bb24382` / `1089354e` / `fe011815` / `cf856d7d` |
| Startup / gate Commit peak / Available low (GB) | 18.09 / 19.99 / 3.60 | 18.09 / 19.63 / 4.03 | gate peak includes 110K needle; after 2000 needle it is 19.62 / 4.01 |
| Decode CPU average (%) | 61.85 | 62.5 | r2 warm short prompts |

R48's three-way comparison with Janas official `2026-12-16 / e4dd00d` and inferzero official `2026.12.25.01 / c4276a48` is in [README.md](README.md). The full test log and raw conditions are in `rounds/REPORT-20261226-R48.md` of my local work repo.

## Older milestones

| Item | R29 128K (2026-12-21) | R27 128K (2026-12-21) |
|---|---:|---:|
| Prefill 8K (tok/s) | 210.0 | 209.3 |
| Decode plan / code / prose / edit (tok/s) | 27.15 / 34.61 / 23.55 / 31.57 | 26.92 / 34.55 / 23.30 / 32.84 |
| 110K needle | 192.6 tok/s PASS | — |
| Quality S1 / S5 / E2E | 3/3 PASS | 3/3 PASS |
| Fixed four prompts | 4/4 identical | 4/4 identical |
| PPL | 4.1388 CPU / 4.1314 GPU token | 4.1863 CPU / 4.1493 GPU token |
| Startup / peak Commit (GB) | 19.04 / 20.85 | 20.84 (peak; R27 report) |

R26 (2026-12-20) was the first GPU chunk prefill run: 8K prefill 214.0 tok/s, decode plan/code/prose/edit 24.15/32.60/22.76/32.07 tok/s, quality 3/3. R35 (2026-12-22) added sampled MTP behind `JANAS_MTP_SAMPLED=1`. Those releases are archived under `D:\Work\llm\releases\` and `D:\Work\llm\tools\` on the test machine.
