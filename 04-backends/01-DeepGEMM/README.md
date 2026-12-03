# DeepGEMM：FP8 / FP4 GEMM Kernel 库

> 仓库：[deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)。本地浅克隆 commit `5081f851`，版本 2.8.2。

DeepGEMM 已从早期的 FP8 GEMM 库演进为统一的 Tensor Core 算子库：FP8 / FP4 / BF16 GEMM、Grouped GEMM、Mega MoE（通信与计算重叠）、MQA indexer、HyperConnection，运行时由 DeepJIT 编译。它刻意不用 CUTLASS 的重模板，定位是学习 GPU kernel 优化的干净样本。

**适用环境（硬门槛）**：SM90（H100 / H800）与 SM100（B200 / GB200），CUDA 12.9+、C++20。4090（SM89）、3090（SM86）不支持；A100 仅保留一套 legacy Triton 实现。

本目录正文按 Day 编号推进，路线是**单内核深潜 → MoE 分组变体 → 系统级融合 → 按需专题**：先用一个真实 shape 打通调用链和一条完整流水线，再回头看这些配置数字是怎么被搜出来的，然后才进 MoE 与 Mega MoE。

## 学习路线

| Day | 内容 | 主要文件 |
| --- | --- | --- |
| Day&nbsp;01 | [**一行调用，穿过五层**](Day01-调用链.md)：从入口到 CUDA 模板经过哪几层？为什么安装期不编译？ | `apis/gemm.hpp` → `sm90_fp8_gemm_1d1d.cuh` |
| Day&nbsp;02 | [**拆开 SM90 单 kernel**](Day02-sm90_fp8_gemm_1d1d.md)：两个 warp-group 怎么分工、barrier 怎么握手、scale 怎么乘进累加器？ | `impls/sm90_fp8_gemm_1d1d.cuh` |
| Day&nbsp;03 | **Tiling 手算**（待补）：`BLOCK_N=120` 的算术强度、`kNumStages=5` 的容量反算，与 [CTA Tiling](../../05-kernel-engineering/deepgemm/cta-tiling.md) 怎么分工？ | `heuristics/sm90.hpp` |
| Day&nbsp;04 | **Heuristics 全流程**：候选为什么是 `24+16k`、周期模型怎么建、怎么打分？ | `heuristics/common.hpp`、`runtime.hpp` |
| Day&nbsp;05 | **SM100：UMMA 与 TMEM**：累加器为什么在 TMEM？FP4 的 `gran_k=32` 怎么打包？为什么限 2 的幂？ | `impls/sm100_fp8_fp4_gemm_1d1d.cuh` |
| Day&nbsp;06 | **scale 布局转换 kernel**：Day01 那次布局转换具体怎么实现？TMA 的 MN-major 重排怎么做？ | `impls/smxx_layout.cuh` |
| Day&nbsp;07 | **MoE 接口分化**：定长与变长分组为什么必须是两个接口？各对应什么场景？ | `apis/gemm.hpp:181` / `:269` |
| Day&nbsp;08 | **masked 与 CUDA Graph**：mask 怎么跳过无效行？为什么和静态形状天然合拍？ | `impls/sm90_fp8_gemm_1d1d.cuh`、`scheduler/gemm.cuh` |
| Day&nbsp;09 | **Mega MoE 整体架构**：Dispatch、L1、SwiGLU、L2、Combine 怎么融进一个 kernel？ | `scheduler/mega_moe.cuh`、`sm100_fp8_fp4_mega_moe.cuh` |
| Day&nbsp;10 | **Warp 角色与 SymBuffer**：三类 Warp 怎么分工？通信与计算怎么重叠？L1 warmup 为什么必须有？ | `layout/sym_buffer.cuh`、`mega_moe.cuh` |
| Day&nbsp;11+ | **按需专题**：MQA Logits、`k_grouped`（wgrad）、gate、mhc、sparse 怎么选？ | `impls/*.cuh` |

**一条约定**：每个 Day 开头先锁定一个可验证的具体问题，全文用同一个真实 shape 逼出结论，不写泛泛的"理论概述"。Day 02 就是这么做的，后续沿用。

**核心源码**（固定到 commit `5081f851`，与本地浅克隆一致）：

- [sm90_fp8_gemm_1d1d.cuh](https://github.com/deepseek-ai/DeepGEMM/blob/5081f8513af57e61696de4f4f04b0e707ffb503e/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d1d.cuh)——SM90 上 1D1D 的 FP8 GEMM kernel，Day 01 逐层调用链最终落到的文件。

状态：Day 01 / 02 已写成源码导读；Day 03 待补。

[返回高性能 Backend](../README.md)
