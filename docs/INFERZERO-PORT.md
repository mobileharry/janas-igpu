# inferzero prefill port notes

This fork includes algorithms, data layouts and kernel structure adapted from
[inferzero](https://github.com/rizagp/inferzero) (Apache License 2.0, Copyright
the inferzero authors). The reference checkout used for the port is
`D:\Work\llm\src\inferzero-src`; the R48 attribution audit was checked against
inferzero release `2026.12.25.01` (tag `c4276a48`, source HEAD `91b0ec67`).
inferzero's `LICENSE` and `NOTICE` are kept unchanged in `docs/inferzero/`.

The upstream Janas-LLM code is GPL-3.0-or-later; this fork remains
GPL-3.0-or-later. Apache-2.0 material is included here under the terms of
Apache-2.0 and the combined work is distributed under GPL-3.0-or-later. Each
file adapted from inferzero keeps its GPL SPDX header and carries the
Apache-2.0 attribution in its header; see `docs/inferzero/LICENSE` and
`docs/inferzero/NOTICE` for the full license and notice text.

## Files adapted

### W8 dense layout and DP4a GEMM

- `src/llm/shaders/w8q8_decode.comp`, `src/llm/shaders/w8q8_gemm.comp`:
  Q8_0 W8 decode and prompt GEMM adapted from inferzero
  `zero/kernels/decode.cl` (`w8_decode_sb`) and `zero/kernels/gemm.cl`
  (Q8_0 DP4a tile).
- `src/llm/shaders/w5k_w8_decode.comp`, `src/llm/shaders/w5k_w8_gemm.comp`,
  `src/llm/shaders/w4k_w8_decode.comp`: Q5_K/Q4_K W8 dense decode and GEMM
  adapted from inferzero `decode.cl` / `gemm.cl` layout 103.
- `src/llm/gpu.c`, `src/llm/gpu_impl.h`, `src/llm/gpu_token_rec.c`,
  `src/llm/gpu_token.c`, `src/llm/gpu_token.h`, `src/llm/gpu_token_impl.h`:
  W8 staging, prompt GEMM dispatch and pipeline wiring.

### Attention and Gated DeltaNet

- `src/llm/shaders/attn_q8.comp`: 16-key prompt attention copied and adapted
  from inferzero `zero/kernels/ops_attn.cl` (`attn_q8`).
- `src/llm/shaders/kv_block.comp`, `src/llm/shaders/kv_state.comp`: row-major
  cache transpose and range state for `attn_q8`'s block layout.
- `src/llm/shaders/gdn_conv.comp`: convolution, SiLU and q/k L2 norm adapted
  from inferzero `ops.cl` (`gdn_conv_tok`).
- `src/llm/gpu_token_rec.c`, `src/llm/gpu_token.c`, `src/llm/gpu_token_impl.h`:
  `attn_q8` and fused Gated DeltaNet command recording.

### QSA and HC streams

- `src/llm/shaders/ix_prep.comp`, `src/llm/shaders/ix_score8.comp`,
  `src/llm/shaders/ix_select.comp`: QSA preparation, eight-row score path and
  top-byte selection adapted from inferzero QSA kernels.
- `src/llm/shaders/hc_norm.comp`, `src/llm/shaders/hc_upmix.comp`: HC stream
  normalization and fused up projection/gated mean adapted from inferzero
  HC kernels (`hc_norm_quant`, `hc_upmix`).
- `src/llm/shaders/norm_quant.comp`: gated attention-output quantization
  epilogue adapted from inferzero `attn_gate_quant`.
- `src/llm/gpu_token_qsa.c`, `src/llm/gpu_token_hc.c`, `src/llm/gpu_token.c`,
  `src/llm/gpu_token_impl.h`, `src/llm/model_gpu.c`: QSA and HC command
  recording plus the Q8_0 concatenated Q|K indexer load.

### MoE experts and planning

- `src/llm/shaders/iq4xs_mmid.comp`, `src/llm/shaders/iq4xs_wmid.comp`,
  `src/llm/shaders/iq4xs_mmq.comp`, `src/llm/shaders/q4k_mmid.comp`: IQ4_XS /
  Q4_K expert tiles and wide-tile structure adapted from inferzero.
- `src/llm/shaders/moe_plan.comp`, `src/llm/gpu_token_moe.c`,
  `src/llm/gpu_impl.h`: GPU MoE plan, expert table and joined MoE stage.

### GGUF loading

- `src/llm/jns_gguf.c`: Q6_K stream-mix up matrices dequantized to Q8_0 on
  read, following inferzero's Q6_K HC handling.

## Removed experimental ports

R48 removed four inferzero-derived experimental shaders that were never
adopted by the default R44 path: `q4k_rg.comp`, `q5k_rg.comp`,
`iq4xs_w8_decode.comp` and `iq4xs_w8_mmid.comp`. No active source references
them. The attribution for the remaining active files is retained.

## Attribution audit

Every active file listed above carries both the upstream GPL-3.0-or-later SPDX
header and an explicit "Portions adapted from inferzero (Apache-2.0)" comment.
The five W8 shaders use the adapted-from-inferzero header directly. Upstream
copyright notices are left intact.

## Acknowledgements

Thanks to the inferzero authors for the algorithms, data layouts and kernels
listed above, and to Maurizio "camauri" Cammalleri and the prabanta-dev/janas
project for the upstream Janas-LLM engine. This fork is independent and is not
affiliated with or endorsed by inferzero or the Janas upstream project.
