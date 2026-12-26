# janas-igpu — fork notes

## What this repo is

`janas-igpu` is an unofficial fork of [Janas-LLM](https://github.com/prabanta-dev/janas) by Maurizio "camauri" Cammalleri. I maintain it for Intel integrated GPUs, mainly on a Core Ultra 7 155H with Arc Graphics, 32 GB shared memory and Windows 11, running Qwen4-35B-A3B.

The upstream engine stays under GPL-3.0-or-later. Parts of the prefill code come from [inferzero](https://github.com/rizagp/inferzero) under Apache-2.0 (Copyright the inferzero authors); `docs/inferzero/` keeps its license and notice, and [docs/INFERZERO-PORT.md](docs/INFERZERO-PORT.md) lists the adapted files. This is not a fork of inferzero.

- Upstream base: `e4dd00d` (Release 2026-12-16, corrected)
- Repositories: [GitHub](https://github.com/mobileharry/janas-igpu) / [Gitee](https://gitee.com/iamharry/janas-igpu)
- Current milestone: R48 on branch `feat/r48-milestone-cleanup`, commit `36cd0cc`, local tag candidate `r48-r44-13g`
- Benchmarks: [BENCHMARKS.md](BENCHMARKS.md); full runs and three-way comparison notes are in `rounds/REPORT-20261226-R48.md` of my local work repo
- Status: experimental. This fork does not replace upstream defaults or production config, and no model files or binaries are included.

## Current state: R48

R48 keeps the accepted R44 behavior. I checked the newest inferzero changes, removed the experimental paths we never used, cleaned comments and dead fields, and finished license attribution and docs. The default profile is still the H10 `Qwen4-35B-A3B-UD-IQ4_XS` GGUF with built-in MTP, 128K context, 13 GiB expert cache, GPU block prefill and CPU decode:

```text
JANAS_CHUNK_PREFILL=1,JANAS_CHUNK_SIZE=512,JANAS_PREFILL_GROUP=64,JANAS_MTP_SAMPLED=1,JANAS_GPU_TOKEN=0,JANAS_GPU_BLOCK=1,JANAS_MOE_JOIN=1
```

The R48 run stays equivalent to R44: fixed four prompts match byte for byte, and the rest of the numbers are in [README.md](README.md) and [BENCHMARKS.md](BENCHMARKS.md).

Things left open on purpose:

- The 2-hour long-session smoke test was not run to completion; the report records it as incomplete.
- asan/tsan were not rerun because this round did not touch threading or synchronization, and the Windows w64devkit build has no sanitizer.
- inferzero's own log shows `moe_rg` spilling 192 bytes per thread on this 155H Windows driver. A faithful whole-tile port is interesting, but it is a separate future round, not part of R48.

## Milestones

- **R48** — final R44 milestone: removed unused two-pass precise, `hc_w8`, `moe_rg`, expert W8 paths and four dead shaders; cleaned Rxx comments; added inferzero attribution and acknowledgements; kept R44 behavior and performance.
- **R44** — accepted baseline for 128K H10 GGUF: GPU block prefill with CPU decode, `JANAS_GPU_TOKEN=0` avoids the failed whole-token retry, and `JANAS_GPU_BLOCK=1` keeps prompt blocks on the GPU.
- **R35** — sampled MTP drafting behind `JANAS_MTP_SAMPLED=1`; temperature 0 keeps the older path.
- **R29** — 128K profile, lazy host-buffer commit and single-block GPU tail prefill.
- **R27 / R26** — explicit 128K hybrid expert cache and the first GPU chunk prefill path for `qwen4exp`.

## Changes from upstream `e4dd00d`

The fork adds GPU chunk prefill for Qwen4 on Intel iGPUs, 128K context support, a hybrid shared-host expert cache, the R44 GPU block prefill profile, sampled MTP, and the inferzero-derived prefill pieces listed in [docs/INFERZERO-PORT.md](docs/INFERZERO-PORT.md). R48 removed the experimental paths that did not make the default; the active path is the R44 profile above.

## Build and run

Build with upstream instructions: `build.sh` on Linux or `build.bat` on Windows, with a C compiler, glslangValidator and Vulkan headers. Model files are not included and remain under their own licenses.

A representative launch on the test machine:

```powershell
$env:JANAS_CHUNK_PREFILL = '1'
$env:JANAS_CHUNK_SIZE = '512'
$env:JANAS_PREFILL_GROUP = '64'
$env:JANAS_MTP_SAMPLED = '1'
$env:JANAS_GPU_TOKEN = '0'
$env:JANAS_GPU_BLOCK = '1'
$env:JANAS_MOE_JOIN = '1'
janas-server.exe Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ctx 131072 --cache 13 --name qwen4-35b --port 8092 --prompt-on auto
```

## Acknowledgements

Thanks to Maurizio "camauri" Cammalleri for Janas and the prabanta-dev/janas project, and to the inferzero authors for the prefill work used here. This fork is independent and is not affiliated with or endorsed by either project.
