# Janas-iGPU

**Janas-iGPU** is an unofficial fork of [Janas-LLM](https://github.com/prabanta-dev/janas) for Intel integrated GPUs. I maintain it for a Core Ultra 7 155H with Intel Arc Graphics, 32 GB shared memory and Windows 11, running Qwen4-35B-A3B with a 128K context.

Repositories: [GitHub](https://github.com/mobileharry/janas-igpu) · [Gitee](https://gitee.com/iamharry/janas-igpu)

| | |
|---|---|
| Upstream base | `e4dd00d` (Janas Release 2026-12-16) |
| Current milestone | **Janas-iGPU R64** (13 GiB expert cache, 128K context), tag `r64-13g` |
| Test machine | Intel Core Ultra 7 155H, Intel Arc iGPU, 32 GB shared memory, Windows 11 |
| Status | Experimental fork; does not replace upstream defaults and is not affiliated with upstream |

Janas itself stays under GPL-3.0-or-later. Some prefill code, data layouts and GPU kernels come from [inferzero](https://github.com/rizagp/inferzero) under Apache-2.0 (Copyright the inferzero authors); see `docs/inferzero/` and [docs/INFERZERO-PORT.md](docs/INFERZERO-PORT.md). This is not a fork of inferzero.

## Why this fork

This fork adds Intel iGPU-oriented Qwen4 support that upstream Janas does not target by default:

- GPU chunk/block prefill on Intel integrated GPUs, with CPU decode and a 128K context.
- Hybrid shared-host expert cache and BSQ4Dense dense/output weights (`qwen4-r61-bsq.gguf` + `.drafthead`).
- Startup gate that waits for the saved expert cache, QSA optimizations, adaptive decode prefetch and conservative sampled-MTP adaptation.
- Reproducible local benchmarks and release notes for a 32 GB laptop.

For what changed, current configuration, build notes, open items and milestone history, read **[FORK.md](FORK.md)**.

## R64 at a glance

Same machine and settings for all columns: Core Ultra 7 155H, Intel Arc iGPU, 32 GB shared memory, Windows 11; temperature 0 and thinking off. The two official columns are historical numbers from the R48 comparison on the H10 `Qwen4-35B-A3B-UD-IQ4_XS` GGUF; Janas-iGPU R64 uses the fork's `qwen4-r61-bsq.gguf` (BSQ4Dense dense/output + IQ4_XS/Q4_K experts), so cross-model columns are a reference, not a bit-identical comparison.

Versions: Janas official `2026-12-16` / `e4dd00d`; inferzero official `2026.12.25.01` / `c4276a48`; Janas-iGPU R64 commits `4846a08` + `5ff8c6f` + `5c0a864` + `20cf553` + release docs, tag `r64-13g`.

| Category | Metric | Janas 2026-12-16 | inferzero 2026.12.25.01 | Janas-iGPU R64 |
|---|---|---:|---:|---:|
| **Prefill** | 8K prefill (tok/s) | 81.1 | 313.8 | **304.5** |
| **Prefill** | 110K needle (tok/s) | — | 228.5 | **187.0** |
| **Decode** | 128K temp0 plan (tok/s) | 29.39 | 17.95 | **33.53** |
| **Decode** | 128K temp0 code (tok/s) | 36.42 | 21.28 | **50.87** |
| **Decode** | 128K temp0 prose (tok/s) | 25.76 | 17.87 | **34.86** |
| **Decode** | 128K temp0 edit (tok/s) | 31.90 | 22.16 | **41.62** |
| **Decode** | 128K temp0 four-prompt geometric mean (tok/s) | 30.62 | 19.72 | **39.66** |
| **Decode** | 6.8K depth median (tok/s) | 19.62 | 16.44 | **32.45** |
| **Accuracy** | PPL | 4.1967 | — | 4.4012 ± 0.3005 |
| **Accuracy** | quality passed (/3) | 3 | 3 | 3 |
| **Accuracy** | numerics passed (/4) | 4 | 4 | 4 |
| **Accuracy** | long-numerics answer | 536 | 536 | 536 |
| **Accuracy** | 2000 needle passed (1=pass) | 1 | 1 | 1 |
| **Memory** | startup Commit (GB) | 28.00 | 17.63 | 17.47 |
| **Memory** | gate Commit peak (GB) | 28.73 | 18.50 | 19.77 |
| **Memory** | gate Available low (GB) | 5.17 | 5.59 | 4.14 |
| **CPU** | decode hot average (%) | 63.05 | 4.9 | 83.9 |

R64's 10-second gate sampling peak is 19.77 GB; a 200 ms check confirmed a ~20.54 GB transient at the end of the 110K needle keep-disk write (1.43 GiB state copy), falling to about 19.1 GB after the write. That is a temporary allocation, not steady memory. Raw runs are kept in my local llm work repo (`rounds/REPORT-20261228-R64.md`, not part of this repository); summary data is in [BENCHMARKS.md](BENCHMARKS.md).

## Quick start

1. **Get the release**: download the R64 Windows x64 archive from [GitHub releases](https://github.com/mobileharry/janas-igpu/releases/tag/r64-13g) or [Gitee releases](https://gitee.com/iamharry/janas-igpu/releases/tag/r64-13g). The tested 26 MB `qwen4-r61-bsq.drafthead` is in the archive's `models\`.
2. **Prepare the model**: `qwen4-r61-bsq.gguf` (31.5 GB) is not included. Generate it locally from the official Unsloth `Qwen4-35B-A3B-UD-IQ4_XS` shards using [docs/MODEL-GENERATION.md](docs/MODEL-GENERATION.md).
3. **Run**: use `start-qwen4-r64.bat` on the test machine, or follow [FORK.md](FORK.md) for the environment variables, calibration cache and `janas-server.exe` command.

Build from source with `build.sh` (Linux/MSYS) or `build.bat` (Windows); prerequisites and tested toolchain versions are in [INSTALL.md](INSTALL.md) and [FORK.md](FORK.md).

## Documentation

- [FORK.md](FORK.md) — fork purpose, R64 changes, environment, model preparation, build/run and open items.
- [BENCHMARKS.md](BENCHMARKS.md) — benchmark methodology and history.
- [INSTALL.md](INSTALL.md) — build prerequisites and installation.
- [docs/MODEL-GENERATION.md](docs/MODEL-GENERATION.md) — exact model repacking and verification steps.
- [UPSTREAM_README.md](UPSTREAM_README.md) — upstream Janas README kept for reference; engine internals, tools and upstream features are documented there.
- [Upstream Janas project](https://github.com/prabanta-dev/janas) — official releases, models and documentation.

## License and credits

Janas is Copyright © 2026 Maurizio "camauri" Cammalleri and is licensed under **GPL-3.0-or-later**; see [LICENSE](LICENSE) and [AUTHORS](AUTHORS). This fork is independent and is not affiliated with or endorsed by the Janas or inferzero projects.

Thanks to Maurizio "camauri" Cammalleri for Janas and the prabanta-dev/janas project, and to the inferzero authors for the prefill work used here.
