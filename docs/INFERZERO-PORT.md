# inferzero port notes

Some of our prefill algorithms, data layouts and GPU kernels come from [inferzero](https://github.com/rizagp/inferzero), Copyright the inferzero authors, Apache License 2.0. I audited this port against inferzero release `2026.12.25.01` (tag `c4276a48`, source HEAD `91b0ec67`); its license and notice are in `docs/inferzero/`.

The upstream Janas code is GPL-3.0-or-later and this fork stays GPL-3.0-or-later. Apache-2.0 pieces are included under Apache-2.0, and the combined work is distributed under GPL-3.0-or-later. Each adapted file keeps its GPL SPDX header and carries the Apache-2.0 attribution line. Upstream copyright notices are unchanged.

## Adapted files

- **W8 dense decode and GEMM:** `w8q8_decode.comp`, `w8q8_gemm.comp`, `w5k_w8_decode.comp`, `w5k_w8_gemm.comp`, `w4k_w8_decode.comp`; wiring in `gpu.c`, `gpu_impl.h`, `gpu_token.c`, `gpu_token.h`, `gpu_token_impl.h`, `gpu_token_rec.c`. The layout follows inferzero's `decode.cl` and `gemm.cl` (Q8_0 and layout 103).
- **Attention and Gated DeltaNet:** `attn_q8.comp` from `ops_attn.cl` (`attn_q8`); `kv_block.comp` and `kv_state.comp` for its block layout; `gdn_conv.comp` from `ops.cl` (`gdn_conv_tok`); command recording in `gpu_token_rec.c`, `gpu_token.c` and `gpu_token_impl.h`.
- **QSA and HC:** `ix_prep.comp`, `ix_score8.comp`, `ix_select.comp`; `hc_norm.comp` and `hc_upmix.comp` following inferzero's HC kernels; `norm_quant.comp` for the gated attention-output epilogue; wiring in `gpu_token_qsa.c`, `gpu_token_hc.c`, `gpu_token.c`, `gpu_token_impl.h` and `model_gpu.c`.
- **MoE experts:** `iq4xs_mmid.comp`, `iq4xs_wmid.comp`, `iq4xs_mmq.comp`, `q4k_mmid.comp`, `moe_plan.comp`, and the plan/table work in `gpu_token_moe.c` and `gpu_impl.h`.
- **GGUF loading:** `jns_gguf.c` converts Q6_K stream-mix up matrices to Q8_0 on read, as inferzero does for Q6_K HC weights.

R48 removed four experimental shaders that never became part of the default path: `q4k_rg.comp`, `q5k_rg.comp`, `iq4xs_w8_decode.comp` and `iq4xs_w8_mmid.comp`. No active code references them.

## Thanks

Thanks to the inferzero authors for the algorithms, layouts and kernels above, and to Maurizio "camauri" Cammalleri and the prabanta-dev/janas project for the upstream Janas-LLM engine. This fork is independent and is not affiliated with or endorsed by either project.
