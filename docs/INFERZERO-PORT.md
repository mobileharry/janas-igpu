# inferzero prefill port notes

This fork includes algorithms, data layouts and kernel structure adapted from
[inferzero](https://github.com/rizagp/inferzero) (Apache License 2.0, Copyright
the inferzero authors). The reference checkout used for the port is
`D:\Work\llm\src\inferzero-src` at commit `bc224e7f` (2026-12-23), whose
`LICENSE` and `NOTICE` are kept in `docs/inferzero/`.

The upstream Janas-LLM code is GPL-3.0-or-later; this fork remains
GPL-3.0-or-later. Apache-2.0 material is included here under the terms of
Apache-2.0 and the combined work is distributed under GPL-3.0-or-later. Each
file adapted from inferzero carries the Apache-2.0 attribution in its header.

## Files adapted

- `src/llm/shaders/w8q8_decode.comp`, `src/llm/shaders/w8q8_gemm.comp`:
  W8 dense layout and DP4a prompt GEMM structure adapted from inferzero
  `zero/kernels/decode.cl` (`w8_decode_sb`) and `zero/kernels/gemm.cl`
  (DP4a Q8_0 tile, TP=8 token batches, 16-lane subgroup rows).
- `src/llm/gpu.c`: W8 staging and prompt GEMM dispatch.
