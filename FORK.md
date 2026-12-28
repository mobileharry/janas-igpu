# Janas-iGPU — fork notes

## What this repo is

**Janas-iGPU** is an unofficial fork of [Janas-LLM](https://github.com/prabanta-dev/janas) by Maurizio "camauri" Cammalleri. I maintain it for Intel integrated GPUs, mainly on a Core Ultra 7 155H with Arc Graphics, 32 GB shared memory and Windows 11, running Qwen4-35B-A3B.

The upstream engine stays under GPL-3.0-or-later. Parts of the prefill code come from [inferzero](https://github.com/rizagp/inferzero) under Apache-2.0 (Copyright the inferzero authors); `docs/inferzero/` keeps its license and notice, and [docs/INFERZERO-PORT.md](docs/INFERZERO-PORT.md) lists the adapted files. This is not a fork of inferzero.

- Upstream base: `e4dd00d` (Release 2026-12-16, corrected)
- Repositories: [GitHub](https://github.com/mobileharry/janas-igpu) / [Gitee](https://gitee.com/iamharry/janas-igpu)
- Current milestone: Janas-iGPU R64 (13GiB 128K milestone) on branch `feat/r64-milestone`, commits `4846a08` + `5ff8c6f` + `5c0a864` + `20cf553` + release docs, tag `r64-13g`
- Benchmarks: [BENCHMARKS.md](BENCHMARKS.md); full runs, three-way comparison and peak investigation are in `rounds/REPORT-20261228-R64.md` of my local work repo
- Status: experimental. This fork does not replace upstream defaults or production config, and no model files or binaries are included in the source repo.

## Current state: Janas-iGPU R64

Janas-iGPU R64 keeps the R62 CPU decode work and R61 BSQ4Dense GPU prefill, and adds the real-Web feel work: startup waits for the saved expert cache before the HTTP port opens; QSA indexer q/k projections share one pool dispatch; per-token RoPE frequencies and sincos are reused; QSA block scoring is parallelised; decode blocks (2–8 tokens, position ≥1024) prefetch the next layer only after a pass that missed experts; sampled MTP tightens its chain cutoff only when recent acceptance is low (`JANAS_DRAFT_ADAPT=0` restores fixed behaviour). Janas-iGPU R64 also fixed two missing env-name entries (`JANAS_PREFETCH_DECODE`, `JANAS_MTP_BATCH_FULL`) found by `test_words`. The profile is `qwen4-r61-bsq.gguf` + `qwen4-r61-bsq.drafthead`: BSQ4Dense dense/output, IQ4_XS/Q4_K routed experts, built-in MTP, 128K context, 13 GiB expert cache, GPU block prefill and CPU decode:

```text
JANAS_CHUNK_PREFILL=1,JANAS_CHUNK_SIZE=512,JANAS_PREFILL_GROUP=64,JANAS_MTP_SAMPLED=1,JANAS_GPU_TOKEN=0,JANAS_GPU_BLOCK=1,JANAS_MOE_JOIN=1,JANAS_TUNE=0,JANAS_BLOCK_THREADS=19
```

The model files are not in this source repository: `qwen4-r61-bsq.gguf` (31,462,678,624 B, SHA-256 `8C2C80379C3259E269386EA50B8EA4731505BB29790E6279E19C27C67C38D908`) must be generated locally from the official source shards, and the tested compact `qwen4-r61-bsq.drafthead` (25,992,900 B, SHA-256 `DB5C8FC6D2B6F7F73481FFDE3901135FF11B8B292164C0834B2D93228C7B12A1`) is shipped in the release archive's `models\`. Janas-iGPU R64 results are in [README.md](README.md) and [BENCHMARKS.md](BENCHMARKS.md).

## Environment and model preparation (Janas-iGPU R64)

Janas-iGPU R64 does not run an arbitrary GGUF: `qwen4-r61-bsq.gguf` is generated locally from the official Unsloth `Qwen4-35B-A3B-UD-IQ4_XS` two-shard GGUF by repacking dense/output to BSQ4Dense/BSQ4G128, keeping the source IQ4_XS/Q4_K routed experts, restoring the source indexer `q_proj`/`k_proj` tensors and keeping the built-in MTP block; `qwen4-r61-bsq.drafthead` is built from the repacked output weight with a 23,803-token CJK draft vocabulary. Full steps, source hashes and output hashes: [docs/MODEL-GENERATION.md](docs/MODEL-GENERATION.md).

All Janas-iGPU R64 environment preparation materials:

- Hardware/OS: Intel Core Ultra 7 155H, Intel Arc Graphics, 32 GB shared memory, Windows 11 build 26300, Intel driver 32.0.101.9261, Vulkan 1.3; ~35 GB free NVMe to run, ~95 GB free while generating the model.
- Toolchain/scripts (download yourself; not bundled): w64devkit GCC 16.2.0 / MinGW-w64 (`https://github.com/skeeto/w64devkit/releases`), Vulkan SDK / `glslangValidator` 16.7.0 (`https://vulkan.lunarg.com/sdk/home`, standalone glslang `https://github.com/KhronosGroup/glslang/releases`), Git for Windows / MSYS bash (`https://git-scm.com/download/win`), Windows PowerShell 5.1 (built into Windows 10/11), Python 3.14.3 (`https://www.python.org/downloads/windows/`, merge/regression scripts only; server has no Python dependency).
- Self-made model tools in the release archive's `model-tools\`: `repack_qwen4.exe`, `make_draft_head.exe`, `make_draft_vocab.exe`, `make_draft_from_gguf.exe`, `make_r61_hybrid.py`, `draft-vocab-cjk23803.txt`, and `blockspec-src\` with `build-model-tools.sh`. Only self-made files are shipped; Python, compilers, Vulkan SDK, Git, drivers and the source model are obtainable separately from the links here or in [docs/MODEL-GENERATION.md](docs/MODEL-GENERATION.md) and are not in the archive.
- Runtime/calibration: `start-qwen4-r64.bat`, 128K context, 13 GiB expert cache, port 8092, the environment list above, `JANAS_SCOPED_RT` off, no `--fast`; calibration cache copied from `tools\janas-igpu-r43-mjh-cal\cache\janas\` (`tuned=2 / hardware=same`, no `keep-*` KV cache).

Things left open on purpose:

- The 2-hour long-session smoke test was not run for the full 2 hours in this Windows w64devkit environment; the Janas-iGPU R64 report records it as incomplete rather than passed.
- asan/ubsan/tsan were not rerun: Janas-iGPU R64 explicitly does not install WSL or Visual Studio, and the Windows w64devkit build has no sanitizer.
- The 20.54 GB Commit transient at the end of 110K needle is the confirmed keep-disk full-state copy; it drops to about 19.1 GB after the write. Code changes to avoid it were not made in Janas-iGPU R64.
- inferzero's own log shows `moe_rg` spilling 192 bytes per thread on this 155H Windows driver; a faithful whole-tile port is a separate future round.

## Milestones

- **Janas-iGPU R64** — 13GiB 128K milestone: startup expert preload gate, QSA projection/block parallelism and RoPE reuse, adaptive decode prefetch, conservative sampled-MTP adaptation, env-name registration fix, full local regression and release docs/three-way comparison.
- **R62** — CPU decode: PLE read-only mapping, HC mix fusion, MoE/QSA scheduling; short-prompt geometric 41.65 tok/s, 6.8K depth 33.25 tok/s, 8K prefill 318.1 tok/s.
- **R61** — BSQ4Dense GPU prefill and cold-start W8 fix: 8K prefill 302.4 tok/s, short-prompt geometric 36.61 tok/s, depth 26.91 tok/s.
- **R48** — final R44 milestone: removed unused two-pass precise, `hc_w8`, `moe_rg`, expert W8 paths and four dead shaders; cleaned Rxx comments; added inferzero attribution and acknowledgements.
- **R44** — accepted 128K H10 IQ4_XS baseline: GPU block prefill with CPU decode, `JANAS_GPU_TOKEN=0`, `JANAS_GPU_BLOCK=1`.
- **R35** — sampled MTP drafting behind `JANAS_MTP_SAMPLED=1`; temperature 0 keeps the older path.
- **R29 / R27 / R26** — 128K profile, lazy host-buffer commit, single-block GPU tail prefill, explicit hybrid expert cache and first GPU chunk prefill for `qwen4exp`.

## Changes from upstream `e4dd00d`

The fork adds GGUF direct-read Qwen4 profiles, GPU chunk/block prefill on Intel iGPUs, 128K context support, a hybrid shared-host expert cache, BSQ4Dense dense/output weights, sampled MTP, PLE read-only mapping and CPU HC/MoE/QSA decode scheduling, plus the inferzero-derived prefill pieces listed in [docs/INFERZERO-PORT.md](docs/INFERZERO-PORT.md). The active profile is the Janas-iGPU R64 one above.

## Build and run

Build with upstream instructions: `build.sh` on Linux or `build.bat` on Windows, with a C compiler, glslangValidator and Vulkan headers. Model files are not included and remain under their own licenses. On Windows with the existing w64devkit:

```powershell
$env:PATH='D:\Program Files\Git\usr\bin;D:\Work\llm\tools\w64devkit\bin;D:\Work\llm\tools\VulkanSDK\Bin;' + $env:PATH
$env:JANAS_OS='windows'; $env:HOSTCC='gcc'; $env:CPATH='D:/Work/llm/tools/VulkanSDK/Include'
D:\Work\llm\tools\w64devkit\bin\bash.exe -lc "./build.sh release clean-test"
```

A representative launch on the test machine:

```powershell
$env:JANAS_CHUNK_PREFILL = '1'
$env:JANAS_CHUNK_SIZE = '512'
$env:JANAS_PREFILL_GROUP = '64'
$env:JANAS_MTP_SAMPLED = '1'
$env:JANAS_GPU_TOKEN = '0'
$env:JANAS_GPU_BLOCK = '1'
$env:JANAS_MOE_JOIN = '1'
$env:JANAS_TUNE = '0'
$env:JANAS_BLOCK_THREADS = '19'
janas-server.exe qwen4-r61-bsq.gguf --ctx 131072 --cache 13 --name qwen4-35b --port 8092 --prompt-on auto
```

## Acknowledgements

Thanks to Maurizio "camauri" Cammalleri for Janas and the prabanta-dev/janas project, and to the inferzero authors for the prefill work used here. This fork is independent and is not affiliated with or endorsed by either project.
