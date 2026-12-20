# janas-igpu — fork notes

## What this repository is

`janas-igpu` is an unofficial fork of [Janas-LLM](https://github.com/prabanta-dev/janas) by Maurizio "camauri" Cammalleri. It is maintained by [Harry Chen](https://gitee.com/iamharry) and targets Intel integrated GPUs, principally the Intel Core Ultra 7 155H with Arc Graphics (Meteor Lake, 32 GB shared memory) running Qwen4-35B-A3B (`qwen4exp`).

- Upstream base: `e4dd00d` (Release 2026-12-16, corrected)
- Fork repository: <https://gitee.com/iamharry/janas-igpu>
- Current milestone: tag `r26-c3-13g` at `82c940f` on branch `feat/qwen4exp-chunk-prefill`
- Status: experimental. This fork does not replace the upstream defaults or production configuration; model files and compiled binaries are not included.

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

## Changes relative to upstream `e4dd00d`

The fork branch contains the following changes on top of upstream, ending at `82c940f`:

- GPU whole-token support for qwen4exp stream-mix weights in mixed BF16 and Q8_0 formats.
- Env-gated f32 precise stream-mix activations and two-pass Q8_K activation quantization for precise HC mixes and routed/shared experts.
- Layer-major GPU chunk prefill for qwen4exp prompts, with chunk/group controls (`JANAS_CHUNK_PREFILL`, `JANAS_CHUNK_SIZE`, `JANAS_PREFILL_GROUP`).
- GPU MTP prompt path and MTP expert arena import.
- R26 memory containment for the 13 GiB expert cache: independent GPU chunk sizing, 64-token CPU block scratch, exclusion of token embedding/output weights from GPU import, virtual-only PLE hole, direct expert-table mapping and reduced HC barriers/parallel fix.
- Server `--think-force` template keyword override commits that preceded R26 on this branch.

A work-in-progress 128K explicit profile is being developed after the R26 tag and is not part of `r26-c3-13g`.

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
