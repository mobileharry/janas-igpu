# Janas-iGPU R64 model generation and environment preparation

Janas-iGPU R64 runs a locally generated single-file model, `qwen4-r61-bsq.gguf`, with a compact draft head, `qwen4-r61-bsq.drafthead`. They are built from the official `Qwen4-35B-A3B-UD-IQ4_XS` GGUF shards. The weights are Apache-2.0 according to the source GGUF metadata. The 31.5 GB `qwen4-r61-bsq.gguf` is not included in this repository or in the release archive and must be generated locally; the 26 MB tested `qwen4-r61-bsq.drafthead` is shipped in the release archive under `models\` because it is small and is the exact R64 artifact.

The release archive contains the self-made model preparation tools under `model-tools\`. Downloadable prerequisites such as Python, the compiler toolchain, Vulkan SDK and Git are documented here with their public download locations, but are not bundled.

## 1. Source model

Download the two `UD-IQ4_XS` shards from Unsloth's repository:

- Hugging Face: `https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF`
- Mirror: `https://hf-mirror.com/unsloth/Qwen4-35B-A3B-GGUF`

Put both files in one directory, for example `models\source\` in the release folder:

| File | Size (bytes) | SHA-256 |
|---|---:|---|
| `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | 20,516,282,464 | `9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832` |
| `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |

The source model has 912 tensors across the two shards: IQ4_XS dense/output weights, IQ4_XS/Q4_K routed experts, BF16 indexer projections, and a built-in `blk.40` MTP block. The Janas-iGPU R64 profile keeps the routed experts and embeddings/router tables at their source format, replaces dense/output tensors with BSQ4Dense/BSQ4G128, and keeps the indexer `q_proj`/`k_proj` tensors from the source file.

Disk space: generation needs about 95 GB free for the two source shards (~31.5 GB), the intermediate `qwen4-srcxp32.gguf` (~31.4 GB), the final `qwen4-r61-bsq.gguf` (~31.5 GB) and the temporary full draft head (~270 MB). After deleting the intermediate files, normal running needs about 35 GB for the model, the 13 GiB expert cache/index and logs.

## 2. Environment preparation

Janas-iGPU R64 was built and tested on this machine. The release archive contains only self-made files; publicly downloadable prerequisites are not bundled, but are listed below with where to get them:

| Item | Janas-iGPU R64 test-machine preparation | Where to get it (download yourself) |
|---|---|---|
| CPU / GPU | Intel Core Ultra 7 155H (16 cores / 22 threads), Intel Arc Graphics (Meteor Lake Xe-LPG) | Hardware; Intel Arc graphics driver from Intel/Windows Update |
| Memory | 32 GB shared LPDDR5 memory (Windows reports 31.5 GB) | Hardware |
| OS / driver | Windows 11 Home Chinese, build 10.0.26300; Intel graphics driver 32.0.101.9261; Vulkan 1.3 driver | Windows 10/11 x64; Intel Arc driver |
| C/C++ compiler | w64devkit GCC 16.2.0 / MinGW-w64 (`D:\Work\llm\tools\w64devkit`) | `https://github.com/skeeto/w64devkit/releases` |
| Shader tools | Vulkan SDK `glslangValidator` 16.7.0 (`D:\Work\llm\tools\VulkanSDK\Bin`, headers in `D:\Work\llm\tools\VulkanSDK\Include`) | Vulkan SDK: `https://vulkan.lunarg.com/sdk/home`; standalone glslang: `https://github.com/KhronosGroup/glslang/releases` |
| Shell / scripts | Git for Windows / MSYS bash; Windows PowerShell 5.1 | Git: `https://git-scm.com/download/win`; PowerShell 5.1 is built into Windows 10/11 |
| Python | Python 3.14.3, needed only for the merge script and regression scripts; `janas-server.exe` does not need Python | `https://www.python.org/downloads/windows/` |
| Source model | Unsloth `Qwen4-35B-A3B-UD-IQ4_XS` two shards (table in section 1) | `https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF` or `https://hf-mirror.com/unsloth/Qwen4-35B-A3B-GGUF` |
| Calibration cache | `cache\janas\` copied from `tools\janas-igpu-r43-mjh-cal\cache\janas\` (`tuned=2 / hardware=same`; contains `attn.txt`, `experts-*.bin`, `gpu_selfcheck`, `hardware.txt`, `tuning.txt`; never copy `keep-*` KV caches) | Bundled in the Janas-iGPU R64 release; recalibrate on other hardware |
| Runtime environment | `JANAS_CHUNK_PREFILL=1,JANAS_CHUNK_SIZE=512,JANAS_PREFILL_GROUP=64,JANAS_MTP_SAMPLED=1,JANAS_GPU_TOKEN=0,JANAS_GPU_BLOCK=1,JANAS_MOE_JOIN=1,JANAS_TUNE=0,JANAS_BLOCK_THREADS=19` | Documented here and in `start-qwen4-r64.bat` |
| Runtime flags | `--ctx 131072 --cache 13 --name qwen4-35b --port 8092 --prompt-on auto`; no `--fast`, no precision reduction, `JANAS_SCOPED_RT` off | Documented here and in `start-qwen4-r64.bat` |
| Model preparation tools | Self-made files in the release's `model-tools\`: `bin\repack_qwen4.exe`, `bin\make_draft_head.exe`, `bin\make_draft_vocab.exe`, `bin\make_draft_from_gguf.exe`, `make_r61_hybrid.py`, `draft-vocab-cjk23803.txt`, and `blockspec-src\` with its build script | Bundled in the Janas-iGPU R64 release because they are local tools not available on the public internet |

Janas-iGPU itself is built on Windows with the existing w64devkit + Git/MSYS bash environment:

```powershell
$env:PATH='D:\Program Files\Git\usr\bin;D:\Work\llm\tools\w64devkit\bin;D:\Work\llm\tools\VulkanSDK\Bin;' + $env:PATH
$env:JANAS_OS='windows'; $env:HOSTCC='gcc'; $env:CPATH='D:/Work/llm/tools/VulkanSDK/Include'
D:\Work\llm\tools\w64devkit\bin\bash.exe -lc "./build.sh release clean-test"
```

## 3. Self-made model tools

The release archive ships these locally built files under `model-tools\`:

- `bin\repack_qwen4.exe` — repacks the two official shards into a blockspec GGUF. It is rebuilt from the current `blockspec` source using the current BSQ4Dense layout; do not replace it with an older pre-layout-conversion build.
- `bin\make_draft_head.exe` — builds a full BSQ4G128 draft head (`248320 × 1088` bytes, raw `270,172,160` bytes) from the repacked model's `output.weight`.
- `bin\make_draft_vocab.exe` — selects the 23,803 token rows listed in `draft-vocab-cjk23803.txt` from the full draft head and writes the `BSDH` header plus rows.
- `bin\make_draft_from_gguf.exe` — direct row-selection utility that reads `output.weight` from a GGUF and writes a compact `.drafthead`; included for diagnostics, not required for the verified hash route below.
- `make_r61_hybrid.py` — merges the repacked model's tensor set with the source file; preserves only `.indexer.q_proj.weight` and `.indexer.k_proj.weight` from the source tensor types and copies all other tensors from the repacked file. Output keeps all metadata except `split.*`.
- `draft-vocab-cjk23803.txt` — the 23,803 token ids used by the Janas-iGPU R64 CJK draft head (16K frequent ASCII/English tokens plus common Chinese single-character tokens, byte-level pieces and common two-character words).
- `blockspec-src\` — the minimum local `blockspec` source tree and `build-model-tools.sh` needed to rebuild the four `.exe` tools on Windows with w64devkit/GCC. Copy it out and run `bash build-model-tools.sh` from `model-tools\blockspec-src`; output goes to `..\bin`.

Hashes of the files in `model-tools\` are listed in `model-tools\SHA256SUMS.txt` in the release archive.

## 4. Generation commands

Run these from the release folder in Windows PowerShell. The commands assume the two source shards are in `models\source\` and the intermediate and outputs are in `models\`. Using other paths is fine; keep the file names paired (`qwen4-r61-bsq.drafthead` must sit beside `qwen4-r61-bsq.gguf`).

### Step 1: repack the source shards

```powershell
.\model-tools\bin\repack_qwen4.exe `
  .\models\qwen4-srcxp32.gguf `
  .\models\source\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf `
  .\models\source\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf `
  srcxp32
```

This writes `qwen4-srcxp32.gguf` (31,442,854,048 bytes in the reference run). The current repacked binary already writes the current BSQ4Dense layout; do not run the old R57 layout-conversion script on this output.

### Step 2: merge source indexer tensors into the final single-file model

```powershell
python .\model-tools\make_r61_hybrid.py `
  .\models\qwen4-srcxp32.gguf `
  .\models\source\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf `
  .\models\qwen4-r61-bsq.gguf
```

Expected final model:

| File | Size (bytes) | SHA-256 |
|---|---:|---|
| `qwen4-r61-bsq.gguf` | 31,462,678,624 | `8C2C80379C3259E269386EA50B8EA4731505BB29790E6279E19C27C67C38D908` |

Only shard 1 is passed to the merge script; the indexer projections it copies are in shard 1.

### Step 3: draft head (shipped in the release)

The exact tested Janas-iGPU R64 draft head is already in the release at `models\qwen4-r61-bsq.drafthead`:

| File | Size (bytes) | SHA-256 |
|---|---:|---|
| `qwen4-r61-bsq.drafthead` | 25,992,900 | `DB5C8FC6D2B6F7F73481FFDE3901135FF11B8B292164C0834B2D93228C7B12A1` |

Use the shipped file with the generated `qwen4-r61-bsq.gguf`. The shipped `model-tools\bin\make_draft_head.exe` and `make_draft_vocab.exe` are retained for rebuilding/diagnosing a compact head:

```powershell
.\model-tools\bin\make_draft_head.exe `
  .\models\qwen4-srcxp32.gguf `
  .\models\qwen4-drafthead.full `
  bsq4
.\model-tools\bin\make_draft_vocab.exe `
  .\models\qwen4-drafthead.full `
  .\model-tools\draft-vocab-cjk23803.txt `
  .\models\qwen4-r61-bsq.drafthead
```

The full draft head is a raw `248320 × 1088` byte table (270,172,160 bytes); the compact head has a 24-byte `BSDH` header, 23,803 uint32 token ids and 23,803 BSQ4G128 rows. The historical R59 draft head was produced before the R57 BSQ4Dense layout conversion, so regenerating it with the current tools can produce different bytes; use the shipped `models\qwen4-r61-bsq.drafthead` when matching the documented Janas-iGPU R64 hash and results.

### Step 4: verify before starting the server

```powershell
Get-FileHash .\models\qwen4-r61-bsq.gguf -Algorithm SHA256
Get-FileHash .\models\qwen4-r61-bsq.drafthead -Algorithm SHA256
```

Both hashes must match the tables above. Then put both files in `models\` (or pass the GGUF path to `start-qwen4-r64.bat`), start the server, and wait until `/health` reports `state=ready` with `preload.done == preload.total`.

The intermediate files `qwen4-srcxp32.gguf` and `qwen4-drafthead.full` may be deleted after verification. Put the generated `qwen4-r61-bsq.gguf` beside the shipped `models\qwen4-r61-bsq.drafthead`. Do not copy `keep-*` KV caches into `cache\janas\`; only the calibration files belong there.

## 5. Notes

- The R48 two-shard `Qwen4-35B-A3B-UD-IQ4_XS` file is the source for Janas-iGPU R64's repack, but it is not the Janas-iGPU R64 runtime file. Do not point the Janas-iGPU R64 profile at the raw two-shard model and expect the documented Janas-iGPU R64 numbers or BSQ4Dense GPU prefill path.
- The downloaded source model and downloadable toolchain/Python are not part of the repository or release archive. The release archives only the self-made binaries, scripts and data needed to reproduce the model files from the official source shards.
- On a machine different from the 155H test machine, run `--calibrate` or `POST /janas/calibration` after starting Janas; speed numbers from `not calibrated` or `hardware=changed` are invalid.
