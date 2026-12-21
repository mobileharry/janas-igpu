# Coding rules — janas-igpu fork

目标：保持改动可维护、可回退，并尽量符合上游 Janas 主线要求，便于以后 PR 上游。

- 遵循上游现有风格与工具：C11、无额外依赖、`.clang-format`，保留 SPDX `GPL-3.0-or-later` 头；只做最小必要改动，优先复用现有路径。
- 不引入试验性开关、临时环境变量、调试打印、未采用旁路或冗余条件；平台差异只保留必要的 `#ifdef`；临时脚本/探针/日志放 `results\`，不得残留 `src\`。
- 确需新增开关时，必须在 PLAN/设计中写明理由与旧结论冲突，必要时登记 `env_names.c`，默认行为不变；未采纳的开关和代码在收尾前删除。
- 构建与测试门：`./build.sh release test` rc=0；改动并发代码时加 `asan`/`tsan`；`-Wall -Wextra -Werror` 下修改文件不得新增 warning，相关单测全部通过。
- 涉及算术的改动必须保持上游承诺：kernel 与 scalar reference 逐位一致，block 一次计算与同一批 token 逐个计算逐位一致。
- 提交上游 PR 前复查上游 `CONTRIBUTING.md` 与当前版权/贡献政策，并补充可复现的实机测量数据。
