# DeepGEMM：FP8 / FP4 GEMM Kernel 库

> 仓库：[deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)。本地浅克隆 commit `5081f851`，版本 2.8.2。

DeepGEMM 已从早期的 FP8 GEMM 库演进为统一的 Tensor Core 算子库：FP8 / FP4 / BF16 GEMM、Grouped GEMM、Mega MoE（通信与计算重叠）、MQA indexer、HyperConnection，运行时由 DeepJIT 编译。它刻意不用 CUTLASS 的重模板，定位是学习 GPU kernel 优化的干净样本。

**适用环境（硬门槛）**：SM90（H100 / H800）与 SM100（B200 / GB200），CUDA 12.9+、C++20。4090（SM89）、3090（SM86）不支持；A100 仅保留一套 legacy Triton 实现。

本目录正文按 Day 编号推进，路线是**单内核深潜 → MoE 分组变体 → 系统级融合 → 按需专题**：先用一个真实 shape 打通调用链和一条完整流水线，再回头看这些配置数字是怎么被搜出来的，然后才进 MoE 与 Mega MoE。

## 学习路线

| Day | 内容 | 核心问题 | 主要文件 |
| --- | --- | --- | --- |
| Day&nbsp;01 | [一行调用，穿过五层](Day01-调用链.md) | 从 `fp8_gemm_nt` 到 CUDA 模板中间经过哪几层？为什么安装期不编译？ | `csrc/apis/gemm.hpp` → `impls/sm90_fp8_gemm_1d1d.cuh` |
| Day&nbsp;02 | [拆开 `sm90_fp8_gemm_1d1d.cuh`](Day02-sm90_fp8_gemm_1d1d.md) | 两个 warp-group 怎么分工、barrier 怎么握手、scale 怎么乘进累加器？全文以 `2536 × 4096 × 7168` 贯穿。 | `impls/sm90_fp8_gemm_1d1d.cuh` |
| Day&nbsp;03 | Tiling 手算（待补） | `BLOCK_N = 120` 的算术强度是多少？`kNumStages = 5` 怎么由容量反算？与 [CTA Tiling](../../05-kernel-engineering/deepgemm/cta-tiling.md) 分工：那边讲理论，这边讲本仓配置。 | `heuristics/sm90.hpp` |
| Day&nbsp;04 | Heuristics 全流程 | 候选为什么是 `24 + 16k`、L1/L2 周期模型怎么建模、`wave_efficiency` 怎么打分？ | `heuristics/common.hpp`、`runtime.hpp` |
| Day&nbsp;05 | SM100 dense：UMMA 与 TMEM | SM100 的累加器为什么在 TMEM 而不是寄存器？FP4 的 `gran_k = 32` 怎么打包？UE8M0 为什么限 2 的幂？ | `impls/sm100_fp8_fp4_gemm_1d1d.cuh` |
| Day&nbsp;06 | scale 布局转换 kernel | Day01 那次"单独的布局转换"具体怎么实现？TMA 要求的 MN-major 重排怎么做？ | `impls/smxx_layout.cuh` |
| Day&nbsp;07 | MoE 接口分化：contiguous vs masked | 定长分组和变长分组为什么必须是两个接口？各对应什么推理场景？ | `csrc/apis/gemm.hpp:181` / `:269` |
| Day&nbsp;08 | `masked` 实现与 CUDA Graph 约束 | mask 在 kernel 内部怎么跳过无效行？为什么它和 CUDA Graph 的静态形状天然合拍？ | `impls/sm90_fp8_gemm_1d1d.cuh` + `scheduler/gemm.cuh` |
| Day&nbsp;09 | Mega MoE 整体架构 | EP Dispatch、Linear1、SwiGLU、Linear2、EP Combine 怎么融进一个 kernel？ | `scheduler/mega_moe.cuh`、`impls/sm100_fp8_fp4_mega_moe.cuh` |
| Day&nbsp;10 | Warp 角色与 SymBuffer | Dispatch / MMA / Epilogue 三类 Warp 怎么分工？NVLink 通信与 Tensor Core 计算怎么重叠？L1 warmup 为什么必须存在？ | `layout/sym_buffer.cuh`、`mega_moe.cuh` 的 `get_num_l1_warmup_waves` |
| Day&nbsp;11+ | 按需专题 | MQA Logits / `k_grouped`（wgrad，训练反向）/ `mega_gate` / `mega_mhc` / sparse 变体 | 对应 `impls/*.cuh` |

**一条约定**：每个 Day 开头先锁定一个可验证的具体问题，全文用同一个真实 shape 逼出结论，不写泛泛的"理论概述"。Day 02 就是这么做的，后续沿用。

**核心源码**（固定到 commit `5081f851`，与本地浅克隆一致）：

- [sm90_fp8_gemm_1d1d.cuh](https://github.com/deepseek-ai/DeepGEMM/blob/5081f8513af57e61696de4f4f04b0e707ffb503e/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d1d.cuh)——SM90 上 1D1D 的 FP8 GEMM kernel，Day 01 逐层调用链最终落到的文件。

状态：Day 01 / 02 已写成源码导读；Day 03 待补。

[返回高性能 Backend](../README.md)
