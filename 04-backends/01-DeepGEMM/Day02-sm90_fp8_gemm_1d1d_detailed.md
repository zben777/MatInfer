# Day 02 附录｜`sm90_fp8_gemm_1d1d.cuh` 逐行详解

> 本篇是 [Day 02](Day02-sm90_fp8_gemm_1d1d.md) 的**物理顺序**版本：那边按 kernel 启动顺序讲，这里从文件第 1 行往下走，27 段全覆盖，不跳段。
> 源码：[sm90_fp8_gemm_1d1d.cuh](https://github.com/deepseek-ai/DeepGEMM/blob/5081f8513af57e61696de4f4f04b0e707ffb503e/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d1d.cuh)，commit `5081f851`、v2.8.2。
> 例子：`M=2536, N=4096, K=7168`。

好，这次我们**从文件第一行开始，按物理顺序完整走一遍**。不跳段，每一块都讲清楚"它在整个流程里的位置"和"为什么需要它"。你用 `M=2536, N=4096, K=7168` 这个例子跟着看。

---

## 第 1 段：文件头与依赖（第 1–23 行）

```cpp
#pragma once
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"
```

防止重复包含 + 屏蔽 clang 对 `CUTLASS_GLOBAL`、`__grid_constant__` 这类非标准 attribute 的警告。

接下来 20 个 `#include` 分四组：

| 组 | 头文件 | 提供什么 |
| :--- | :--- | :--- |
| **CUTLASS** | `barrier.h`、`reg_reconfig.h` | `ClusterTransactionBarrier`（mbarrier 封装）、`warpgroup_reg_alloc/dealloc` |
| **CuTe** | `int_tuple.hpp`、`copy_sm90_tma.hpp`、`copy_sm90_desc.hpp`、`cluster_sm90.hpp` | TMA 指令封装、descriptor 操作、cluster 同步 |
| **DeepGEMM 公共层** | `common/` 下的 `cute_tie`、`math`、`utils`、`tma_copy`、`types` | `CUTE_TIE_DECL` 解包宏、`constexpr_align`、`PatternVisitor`、`tma::copy`、`GemmType` |
| **DeepGEMM PTX/其他** | `ptx/` 下的 `ld_st`、`tma`、`utils`、`wgmma`、`mma/sm90.cuh`、`scheduler/gemm.cuh`、`comm/barrier.cuh` | `ld_shared/st_shared`、`tensor_map_replace_*`、`warpgroup_arrive/commit/wait`、`FP8MMASelector`、`Scheduler` |

**要点**：依赖列表本身告诉你这个 kernel 站在哪些基础设施上。后面看到 `Barrier`、`WGMMA`、`tma::copy` 时，你知道它们从哪来。

---

## 第 2 段：模板参数（第 25–36 行）

```cpp
template <uint32_t SHAPE_M, uint32_t SHAPE_N, uint32_t SHAPE_K,
          uint32_t kNumGroups,
          uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
          uint32_t kSwizzleAMode, uint32_t kSwizzleBMode,
          uint32_t kNumStages,
          uint32_t kNumTMAThreads, uint32_t kNumMathThreads,
          uint32_t kNumTMAMulticast, bool kIsTMAMulticastOnA,
          uint32_t kNumSMs,
          GemmType kGemmType, typename cd_dtype_t>
```

全是**编译期常量**，由 JIT 在运行时根据 `(M, N, K)` 填进去。在你的例子里（实际 heuristics 输出）：

| 参数 | 值 | 含义 |
| :--- | :--- | :--- |
| `SHAPE_M/N/K` | 2536 / 4096 / 7168（或 0） | 编译期已知形状；0 表示运行时才知道 |
| `kNumGroups` | 1 | MoE 的 group 数，Normal 模式无意义 |
| `BLOCK_M/N/K` | 128 / 120 / 128 | 一个 CTA 负责的输出 tile 尺寸和 K 切块 |
| `kSwizzleAMode/B` | 128B | TMA 写入共享内存时的 XOR 模式，消除 bank conflict |
| `kNumStages` | 5 | 流水线深度，共享内存里几份 A/B 缓冲区 |
| `kNumTMAThreads` | 128 | TMA warpgroup 的线程数 |
| `kNumMathThreads` | 256 | Math warpgroup 的线程数 |
| `kNumTMAMulticast` | 1（Normal） | TMA 多播份数 |
| `kIsTMAMulticastOnA` | true | 多播作用在 A 还是 B 上 |
| `kNumSMs` | 132（H800） | persistent kernel 的 grid 大小 |
| `kGemmType` | Normal | Normal 或 KGroupedContiguous |
| `cd_dtype_t` | float | 输出类型，这个 kernel 只支持 FP32 |

**为什么必须是模板参数**：它们决定共享内存大小、寄存器预算、循环展开次数、TMA descriptor 的 stride 和 swizzle 模式。编进模板，编译器才能在编译期做常量折叠、循环展开、寄存器分配——这是 JIT 的核心价值。

---

## 第 3 段：函数签名（第 37–47 行）

```cpp
CUTLASS_GLOBAL __launch_bounds__(kNumTMAThreads + kNumMathThreads, 1) void
sm90_fp8_gemm_1d1d_impl(__nv_fp8_e4m3* gmem_a_ptr, __nv_fp8_e4m3* gmem_b_ptr,
                        int* grouped_layout,
                        cute::TmaDescriptor* tensor_map_buffer,
                        uint32_t shape_m, uint32_t shape_n, uint32_t shape_k,
                        const __grid_constant__ cute::TmaDescriptor tensor_map_a_base,
                        const __grid_constant__ cute::TmaDescriptor tensor_map_b_base,
                        const __grid_constant__ cute::TmaDescriptor tensor_map_sfa,
                        const __grid_constant__ cute::TmaDescriptor tensor_map_sfb,
                        const __grid_constant__ cute::TmaDescriptor tensor_map_cd)
```

`__launch_bounds__(384, 1)`：每 CTA 最多 384 条线程（128 TMA + 256 Math），每 SM 至少驻留 1 个 CTA。384/32 = **12 个 Warp**。

参数分三类：
1. **裸指针**：`gmem_a_ptr`、`gmem_b_ptr` 指向 A/B 的 FP8 数据；`grouped_layout` 是 MoE 的 group 布局（Normal 模式传 nullptr）；`tensor_map_buffer` 是 KGrouped 模式下动态改 descriptor 用的全局缓冲区。
2. **运行时形状**：`shape_m/n/k`，如果模板参数为 0 就用它们。
3. **`__grid_constant__` descriptor**：5 个 TMA descriptor（A、B、SFA、SFB、CD），由 host 端构造好传进来。`__grid_constant__` 表示它们放在 kernel 参数区，不占线程寄存器，所有线程共享同一份只读副本。

---

## 第 4 段：架构门槛与静态断言（第 48–70 行）

```cpp
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900)) or defined(__CLION_IDE__)
```

只有 SM90+ 才编译下面的代码。

```cpp
DG_STATIC_ASSERT(kNumTMAThreads == 128 and kNumMathThreads % 128 == 0, "Invalid Threads");
```
TMA 必须是一个完整 warpgroup（128 线程），Math 必须是 warpgroup 的整数倍（256 = 2×128）。

```cpp
DG_STATIC_ASSERT(BLOCK_K == 128, "Only support per-128-channel FP8 scaling");
```
**这是最硬的约束**：FP8 细粒度缩放的粒度是 128，所以 `BLOCK_K` 必须等于 128。你的例子里 K=7168 切成 56 个 128 的块（7168 = 56 × 128，整除，没有尾块）。

```cpp
DG_STATIC_ASSERT(kGemmType == GemmType::Normal or kGemmType == GemmType::KGroupedContiguous, "Invalid GEMM type");
DG_STATIC_ASSERT(cute::is_same_v<cd_dtype_t, float>, "Invalid C/D data dtype");
```
只支持两种 GEMM 类型，输出必须是 FP32。

```cpp
using WGMMA = typename mma::sm90::FP8MMASelector<BLOCK_N>::type;
using Barrier = cutlass::arch::ClusterTransactionBarrier;
DG_STATIC_ASSERT(BLOCK_M % WGMMA::M == 0, "Invalid block size");
```
`FP8MMASelector<BLOCK_N>` 根据 `BLOCK_N` 选出具体的 WGMMA 形状（`WGMMA::M=64`，`WGMMA::K=32`，N 由 `BLOCK_N` 决定）。`BLOCK_M` 必须是 `WGMMA::M`（64）的整数倍——你的例子里 `BLOCK_M=128`，需要 2 个 warpgroup 各负责 64 行。

---

## 第 5 段：Shape 覆盖（第 72–75 行）

```cpp
shape_m = SHAPE_M != 0 ? SHAPE_M : shape_m;
shape_n = SHAPE_N != 0 ? SHAPE_N : shape_n;
shape_k = SHAPE_K != 0 ? SHAPE_K : shape_k;
```

**编译期常量优先**。如果 JIT 已经把 2536/4096/7168 填进模板，这里就用模板值覆盖运行时参数，后续所有计算都用编译期常量，编译器可以做更多优化。如果模板参数是 0，就保留运行时传的值。

---

## 第 6 段：共享内存大小计算（第 77–91 行）

这一段全是 `static constexpr`，**编译期就算出每个区域占多少字节**。以你的例子（`BLOCK_M=128, BLOCK_N=120, BLOCK_K=128, kNumStages=5`）来算：

```cpp
static constexpr uint32_t SMEM_TENSOR_MAP_SIZE = (kGemmType == GemmType::KGroupedContiguous ? sizeof(cute::TmaDescriptor) * 2 : 0);
```
Normal 模式下是 **0**；KGrouped 模式需要 2 份 descriptor（A、B）放共享内存。

```cpp
static constexpr uint32_t SMEM_D_SIZE = BLOCK_M * BLOCK_N * sizeof(float);
```
输出暂存区：`128 × 120 × 4 = 61,440 字节 = 60 KB`。

```cpp
static constexpr uint32_t SMEM_A_SIZE_PER_STAGE = BLOCK_M * BLOCK_K * sizeof(__nv_fp8_e4m3);
```
每个 stage 的 A 块：`128 × 128 × 1 = 16,384 字节 = 16 KB`。

```cpp
static constexpr uint32_t SMEM_B_SIZE_PER_STAGE = BLOCK_N * BLOCK_K * sizeof(__nv_fp8_e4m3);
```
每个 stage 的 B 块：`120 × 128 × 1 = 15,360 字节 = 15 KB`。

```cpp
static constexpr uint32_t SMEM_SFA_SIZE_PER_STAGE = BLOCK_M * sizeof(float);
static constexpr uint32_t SMEM_SFB_SIZE_PER_STAGE = BLOCK_N * sizeof(float);
static constexpr uint32_t ALIGNED_SMEM_SFB_SIZE_PER_STAGE = math::constexpr_align(SMEM_SFB_SIZE_PER_STAGE, 128u);
```
SFA：`128 × 4 = 512 B`；SFB：`120 × 4 = 480 B`，向上对齐到 128 的倍数 → **512 B**。

```cpp
DG_STATIC_ASSERT(SMEM_SFA_SIZE_PER_STAGE % 128 == 0, "Invalid TMA alignment");
```
512 % 128 = 0，通过。

**总账**（`kNumStages=5`）：

| 区域 | 大小 |
| :--- | :--- |
| D 区 | 60 KB |
| A 区（5 stage） | 5 × 16 KB = 80 KB |
| B 区（5 stage） | 5 × 15 KB = 75 KB |
| SFA 区（5 stage） | 5 × 512 B = 2.5 KB |
| SFB 区（5 stage） | 5 × 512 B = 2.5 KB |
| Barrier | 很小 |
| **合计** | **约 220 KB** |

H800 每个 SM 的共享内存上限是 **228 KB**，220 KB 放得下，余量只有 **8 KB**。这就是为什么 `kNumStages` 只能取 5 不能取 6——6 个 stage 的 A/B 会多出 31 KB，直接超限。

---

## 第 7 段：Warp / Lane 索引（第 93–95 行）

```cpp
const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
const uint32_t lane_idx = threadIdx.x % 32;
```

- **`warp_idx`**：当前线程属于第几个 Warp（0–11）。`__shfl_sync` 把 lane 0 的值广播给全 Warp，让编译器只分配一份寄存器。
- **`lane_idx`**：当前线程在 Warp 内的编号（0–31）。

你的例子里 384 条线程 → 12 个 Warp：Warp 0–7 是 Math，Warp 8–11 是 TMA。

---

## 第 8 段：TMA Descriptor 预取（第 97–105 行）

```cpp
if (warp_idx == kNumMathThreads / 32 and cute::elect_one_sync()) {
    cute::prefetch_tma_descriptor(&tensor_map_a_base);
    cute::prefetch_tma_descriptor(&tensor_map_b_base);
    cute::prefetch_tma_descriptor(&tensor_map_sfa);
    cute::prefetch_tma_descriptor(&tensor_map_sfb);
    cute::prefetch_tma_descriptor(&tensor_map_cd);
}
__syncwarp();
```

`kNumMathThreads / 32 = 8`，所以只有 **Warp 8** 进入。`elect_one_sync()` 让 32 条 lane 里只有 **1 条**执行这 5 行预取。

**预取的作用**：把 5 份 TMA descriptor 从 HBM 提前读到 L2 缓存。descriptor 是 TMA 硬件执行搬运前必须读的"说明书"，预取避免了主循环里每次 TMA 前都去 HBM 读 descriptor 的延迟。

**`__syncwarp()`**：Warp 8 的 32 条 lane 在这里集合，确保预取指令已经发射，后续代码不会在预取还没发起时就去用 descriptor。

---

## 第 9 段：共享内存切分（第 107–143 行）

```cpp
extern __shared__ __align__(1024) uint8_t smem_buffer[];
```

动态共享内存的起始地址，**1024 字节对齐**（128B swizzle 的要求）。

```cpp
DG_STATIC_ASSERT(SMEM_D_SIZE % 1024 == 0, "Shared memory of A/B must be aligned to 1024 bytes");
```
D 区大小必须是 1024 的倍数。60 KB % 1024 = 0，通过。

然后代码用 `PatternVisitor` 把共享内存切成五块：

```cpp
auto smem_d = reinterpret_cast<float*>(smem_buffer + SMEM_TENSOR_MAP_SIZE);
// ← D 区从 tensor map 之后开始（Normal 模式下偏移 0）

auto smem_a = utils::PatternVisitor([&](const uint32_t& i) {
    return reinterpret_cast<__nv_fp8_e4m3*>(smem_buffer + (SMEM_TENSOR_MAP_SIZE + SMEM_D_SIZE + i * SMEM_A_SIZE_PER_STAGE)); 
});
// ← smem_a[i] = 起始 + 0 + 60KB + i×16KB

auto smem_b = utils::PatternVisitor([&](const uint32_t& i) {
    return reinterpret_cast<__nv_fp8_e4m3*>(smem_buffer + (SMEM_TENSOR_MAP_SIZE + SMEM_D_SIZE + kNumStages * SMEM_A_SIZE_PER_STAGE + i * SMEM_B_SIZE_PER_STAGE));
});
// ← smem_b[i] = 起始 + 0 + 60KB + 5×16KB + i×15KB

constexpr auto SMEM_SF_OFFSET = SMEM_TENSOR_MAP_SIZE + SMEM_D_SIZE + kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE);
// ← scale 区起始 = 0 + 60KB + 5×(16+15)KB = 215 KB

auto smem_sfa = utils::PatternVisitor([&](const uint32_t& i) {
    return reinterpret_cast<float*>(smem_buffer + (SMEM_SF_OFFSET + i * SMEM_SFA_SIZE_PER_STAGE));
});
// ← smem_sfa[i] = 215KB + i×512B

auto smem_sfb = utils::PatternVisitor([&](const uint32_t& i) {
    return reinterpret_cast<float*>(smem_buffer + (SMEM_SF_OFFSET + kNumStages * SMEM_SFA_SIZE_PER_STAGE + i * ALIGNED_SMEM_SFB_SIZE_PER_STAGE));
});
// ← smem_sfb[i] = 215KB + 5×512B + i×512B
```

**关键点**：所有指针都是**编译期常量偏移**，运行时零开销。`PatternVisitor` 只是让 `smem_a[i]` 这种写法能工作。

接着切分 barrier 区：

```cpp
constexpr auto SMEM_BARRIER_OFFSET = SMEM_SF_OFFSET + kNumStages * (SMEM_SFA_SIZE_PER_STAGE + ALIGNED_SMEM_SFB_SIZE_PER_STAGE);
// ← barrier 区起始 = 215KB + 5×(512+512)B ≈ 220 KB

auto full_barriers = utils::PatternVisitor([&](const uint32_t& i) {
    return reinterpret_cast<Barrier*>(smem_buffer + (SMEM_BARRIER_OFFSET + i * static_cast<uint32_t>(sizeof(Barrier))));
});
// ← full_barriers[i] = 220KB + i×sizeof(Barrier)

auto empty_barriers = utils::PatternVisitor([&](const uint32_t& i) {
    return reinterpret_cast<Barrier*>(smem_buffer + (SMEM_BARRIER_OFFSET + (kNumStages + i) * static_cast<uint32_t>(sizeof(Barrier))));
});
// ← empty_barriers[i] = 220KB + (5+i)×sizeof(Barrier)
```

**整个共享内存的布局**：`[D: 0–60KB] [A: 60–140KB] [B: 140–215KB] [SF: 215–220KB] [Barrier: 220KB+]`。

---

## 第 10 段：Barrier 初始化（第 145–163 行）

```cpp
if (warp_idx == kNumMathThreads / 32 + 1 and cute::elect_one_sync()) {
```

`kNumMathThreads / 32 + 1 = 9`，所以只有 **Warp 9** 进入，且只选 **1 条 lane**。Warp 8 在做 descriptor 预取，Warp 9 并行做 barrier 初始化。

```cpp
    if constexpr (kGemmType == GemmType::KGroupedContiguous) {
        *smem_tensor_map_a = tensor_map_a_base;
        *smem_tensor_map_b = tensor_map_b_base;
    }
```
KGrouped 模式：把 descriptor 从参数区复制到共享内存，方便后面动态改。Normal 模式跳过。

```cpp
    for (uint32_t i = 0; i < kNumStages; ++ i) {
        full_barriers[i]->init(1);
        empty_barriers[i]->init(kNumTMAMulticast * kNumMathThreads / 32);
    }
```

**这是生产者-消费者的核心初始化**：

- `full_barriers[i]->init(1)`：期望 **1 次** arrive。TMA 硬件搬完数据后自动 arrive 一次，barrier 翻转，通知 Math"数据到了"。
- `empty_barriers[i]->init(8)`：期望 **8 次** arrive。Math 的 8 个 Warp 各 arrive 一次，凑满后 barrier 翻转，通知 TMA"这个 stage 可以覆写了"。

**为什么 empty 是 8 而不是 1？** 因为一个 stage 的数据会被 8 个 Math Warp 同时读取。只有所有 8 个 Warp 都明确表示"我不再需要这块数据了"，TMA 才能安全覆写。如果只等 1 个 Warp 就放行，另外 7 个 Warp 可能还在读，TMA 一覆写，它们就读到脏数据。

```cpp
    cutlass::arch::fence_barrier_init();
}
```

**内存屏障**，确保 barrier 的初始化值对 TMA 硬件（异步代理）可见。没有它，TMA 可能读到未初始化的 barrier 状态。

---

## 第 11 段：全局同步（第 165–166 行）

```cpp
(kNumTMAMulticast > 1) ? comm::cluster_sync_with_relaxed_arrive() : __syncthreads();
```

你的例子里 `kNumTMAMulticast=1`，走 `__syncthreads()`。作用是：**确保 descriptor 预取已发射、barrier 初始化已完成，所有 384 条线程站在同一起跑线**。

过了这一行，TMA Warp 就会开始发 TMA 指令，Math Warpgroup 就会开始等 full_barrier。

---

## 第 12 段：流水线展开与寄存器预算（第 168–174 行）

```cpp
constexpr uint32_t kNumPipelineUnrolls = (kGemmType == GemmType::KGroupedContiguous ? 0 : kNumStages);
```

Normal 模式：`kNumPipelineUnrolls = 5`，主循环里的 K 块循环会被 `#pragma unroll 5` 展开 5 次。KGrouped 模式：0，不展开（K 长度动态）。

```cpp
constexpr uint32_t kNumTMARegisters = (kNumPipelineUnrolls == 0 ? 40 : 24);
constexpr uint32_t kNumMathRegisters = (kNumPipelineUnrolls == 0 ? 232 : 240);
```

**寄存器零和博弈**：

- TMA Warp 只需要 24 个寄存器（算地址、发 TMA、等 barrier）。
- Math Warpgroup 需要 240 个寄存器（`accum` + `final_accum` + `scales_b`）。
- SM 总共 65536 个寄存器。TMA 128 线程 × 24 = 3072，Math 256 线程 × 240 = 61440，合计 64512 ≤ 65536，刚好放得下。

---

## 第 13 段：PDL 同步与 Scheduler 初始化（第 176–181 行）

```cpp
cudaGridDependencySynchronize();
```

**Programmatic Dependent Launch（PDL）**：等前一个 kernel（如果有）写完 A/B 数据。单 kernel 场景几乎零开销。

```cpp
uint32_t m_block_idx, n_block_idx;
auto scheduler = sched::Scheduler<...>(shape_m, shape_n, shape_k, grouped_layout);
```

Scheduler 拿到 `(2536, 4096, 7168)`，知道有 **20 × 35 = 700 个输出 tile**（`ceil(2536/128)=20`，`ceil(4096/120)=35`）。它是 persistent 的：每个 SM 通过 `get_next_block(m_block_idx, n_block_idx)` 反复领 tile。

---

## 第 14 段：流水线节拍器（第 183–188 行）

```cpp
const auto get_pipeline = [=](const uint32_t& iter_idx) -> cute::tuple<uint32_t, uint32_t> {
    return {iter_idx % kNumStages, (iter_idx / kNumStages) & 1};
};
uint32_t iter_idx = 0;
```

给定迭代序号 `iter_idx`，返回 `(stage_idx, phase)`：

- `stage_idx = iter_idx % 5`：在 0–4 循环。
- `phase = (iter_idx / 5) & 1`：每 5 次翻转一次，区分同一 barrier 的不同轮次。

**`iter_idx` 定义在所有 tile 的循环之外**，跨 tile 持续递增。上一个 tile 的最后一次迭代和下一个 tile 的第一次迭代在 stage/phase 上是连续的，流水线在 tile 边界无需排空重启。

---

## 第 15 段：TMA 分支入口（第 190–197 行）

```cpp
if (warp_idx >= kNumMathThreads / 32) {
    cutlass::arch::warpgroup_reg_dealloc<kNumTMARegisters>();
    if (warp_idx == kNumMathThreads / 32 and cute::elect_one_sync()) {
        uint32_t last_group_idx = kNumGroups;
```

`warp_idx >= 8`，Warp 8–11 进入 TMA 分支。`warpgroup_reg_dealloc<24>()` 把寄存器释放到 24 个，腾给 Math 用。

**只有 Warp 8 的 1 条 lane 进入真正的 TMA 循环**。Warp 9–11 在初始化完 barrier 后就空闲了。

---

## 第 16 段：TMA 主循环——领 tile、算元数据（第 199–227 行）

```cpp
while (scheduler.get_next_block(m_block_idx, n_block_idx)) {
```

persistent 循环：反复领 tile，直到 700 个 tile 领完。

```cpp
    if (kGemmType == GemmType::KGroupedContiguous and scheduler.current_shape_k == 0)
        continue;
```
KGrouped 模式下，如果当前 group 的 K 为 0，跳过。Normal 模式不触发。

```cpp
    const bool is_tma_multicast_valid = scheduler.is_tma_multicast_valid(m_block_idx);
    const uint32_t num_tma_multicast_a = (kIsTMAMulticastOnA and is_tma_multicast_valid) ? kNumTMAMulticast : 1;
    const uint32_t num_tma_multicast_b = (not kIsTMAMulticastOnA and is_tma_multicast_valid) ? kNumTMAMulticast : 1;
```
Normal 模式下 `kNumTMAMulticast=1`，两个变量都是 1，可以忽略。

```cpp
    const uint32_t num_k_blocks = math::ceil_div(scheduler.current_shape_k, BLOCK_K);
```
**`ceil(7168/128) = 56`**。每个 tile 要做 56 次 K 循环，K 方向整除，没有尾块。

```cpp
    const uint32_t m_idx = m_block_idx * BLOCK_M;
    const uint32_t n_idx = n_block_idx * BLOCK_N;
```
当前 tile 在 M/N 方向的起始坐标。

---

## 第 17 段：KGrouped 的 descriptor 动态更新（第 229–263 行）

```cpp
if (kGemmType == GemmType::KGroupedContiguous and last_group_idx != scheduler.current_group_idx) {
```

**Normal 模式完全不执行这一段**。KGrouped 模式下，每个 group 的 K 偏移和 stride 不同，必须动态改 descriptor。`tma_desc_commit_group/wait_group` 确保修改不会和正在飞的 TMA 指令冲突，`tensor_map_release/acquire_gpu` 确保修改对 TMA 硬件可见。

---

## 第 18 段：TMA 内层循环——发指令（第 265–290 行）

```cpp
#pragma unroll kNumPipelineUnrolls
for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; ++ k_block_idx) {
```

K 循环，56 次。`#pragma unroll 5` 展开 5 次。

```cpp
    CUTE_TIE_DECL(get_pipeline(iter_idx ++), stage_idx, phase);
    empty_barriers[stage_idx]->wait(phase ^ 1);
```

**等消费者释放缓冲区**。`phase ^ 1` 是因为 empty barrier 的相位和 full 相反。第一次（`iter_idx=0, stage_idx=0, phase=0`）时 `wait(1)`，而 barrier 当前 parity 是 0，`0 != 1`，**立即通过**（格子初始是空的）。

```cpp
    auto& full_barrier = *full_barriers[stage_idx];
    const uint32_t k_idx = k_block_idx * BLOCK_K;
    const uint32_t sf_k_idx = scheduler.current_k_start / BLOCK_K + k_block_idx;
```
`k_idx` 是当前 K 块的起始列；`sf_k_idx` 是 scale 的 K 索引（Normal 模式下就是 `k_block_idx`）。

```cpp
    tma::copy<BLOCK_M, BLOCK_K, 0>(&tensor_map_sfa, &full_barrier, smem_sfa[stage_idx], m_idx, sf_k_idx, num_tma_multicast_a);
    tma::copy<BLOCK_N, BLOCK_K, 0>(&tensor_map_sfb, &full_barrier, smem_sfb[stage_idx], n_idx, sf_k_idx, num_tma_multicast_b);
    tma::copy<BLOCK_K, BLOCK_M, kSwizzleAMode>(tensor_map_a_ptr, &full_barrier, smem_a[stage_idx], k_idx, m_idx, num_tma_multicast_a);
    tma::copy<BLOCK_K, BLOCK_N, kSwizzleBMode>(tensor_map_b_ptr, &full_barrier, smem_b[stage_idx], k_idx, n_idx, num_tma_multicast_b);
```

**发 4 条 TMA 指令**，分别搬 SFA、SFB、A、B。A/B 用 `kSwizzleAMode/B` 指定 swizzle 模式，TMA 硬件在写入共享内存时自动做 XOR 重排，消除后续 WGMMA 读取的 bank conflict。

**TMA 指令是异步的**：发完立刻返回，不等数据落地。

```cpp
    full_barrier.arrive_and_expect_tx(SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE + SMEM_SFA_SIZE_PER_STAGE + SMEM_SFB_SIZE_PER_STAGE);
```

**一次记账**：告诉 barrier 这次 TMA 总共要搬多少字节（16KB + 15KB + 512B + 512B ≈ 32 KB）。TMA 硬件搬完这么多字节后，自动对 `full_barrier` 执行一次 `arrive`，barrier 翻转，通知 Math"数据齐了"。

---

## 第 19 段：TMA 收尾（第 292–300 行）

```cpp
if constexpr (kNumTMAMulticast > 1) {
    for (uint32_t s = 0; s < kNumStages; ++ s) {
        CUTE_TIE_DECL(get_pipeline(iter_idx ++), stage_idx, phase);
        empty_barriers[stage_idx]->wait(phase ^ 1);
    }
}
```

**Normal 模式不执行**。只有开了 multicast 才需要额外等一轮 empty barrier，确保分布式共享内存的 barrier 能安全析构。

---

## 第 20 段：Math 分支入口（第 302–312 行）

```cpp
} else {
    cutlass::arch::warpgroup_reg_alloc<kNumMathRegisters>();
    const auto math_wg_idx = __shfl_sync(0xffffffff, threadIdx.x / 128, 0);
    const auto row_idx = lane_idx / 4, col_idx = lane_idx % 4;
    const auto r_0 = warp_idx * 16 + row_idx, r_1 = r_0 + 8;
```

Warp 0–7 进入 Math 分支。`warpgroup_reg_alloc<240>()` 申请 240 个寄存器。

- `math_wg_idx`：当前线程属于第几个 Math warpgroup（0 或 1），决定负责 `BLOCK_M=128` 中的哪 64 行。
- `row_idx = lane_idx / 4`：把 32 条 lane 分成 8 组，每组 4 条 lane，对应 8 个行位置。
- `col_idx = lane_idx % 4`：组内 4 条 lane，对应 4 个列位置。
- `r_0 = warp_idx * 16 + row_idx`：每个 Warp 负责 16 行（8 Warp × 16 = 128 行）。
- `r_1 = r_0 + 8`：每个 lane 负责两行（相差 8）。

---

## 第 21 段：Math 主循环——领 tile、初始化累加器（第 314–331 行）

```cpp
while (scheduler.get_next_block(m_block_idx, n_block_idx)) {
```

和 TMA 分支相同的 persistent 循环。

```cpp
    const uint32_t current_shape_k = (kGemmType == GemmType::KGroupedContiguous ? scheduler.current_shape_k : shape_k);
    const uint32_t num_k_blocks = math::ceil_div(current_shape_k, BLOCK_K);
```
Normal 模式：`current_shape_k = 7168`，`num_k_blocks = 56`。

```cpp
    float accum[WGMMA::kNumAccum], final_accum[WGMMA::kNumAccum] = {0};
    float2 scales_b[WGMMA::kNumAccum / 4];
```

- `accum`：Tensor Core 的 FP8 局部累加器，每个 K 块重置。
- `final_accum`：FP32 高精度累加器，跨 56 个 K 块持续累加，初始化为 0。
- `scales_b`：B 的 scale 暂存，按 `float2` 成对读。

---

## 第 22 段：empty barrier 的 arrive 逻辑（第 333–342 行）

```cpp
auto empty_barrier_arrive = [&](uint32_t s) {
    if constexpr (kNumTMAMulticast == 1) {
        lane_idx == 0 ? empty_barriers[s]->arrive() : void();
    } else {
        auto target_cta = scheduler.is_peer_cta_alive ? lane_idx : cute::block_rank_in_cluster();
        lane_idx < kNumTMAMulticast ? empty_barriers[s]->arrive(target_cta) : void();
    }
};
```

Normal 模式下只有 `lane_idx == 0` 执行 arrive。每个 Math Warp 的 lane 0 各 arrive 一次，8 个 Warp 凑满 `init(8)` 的期望计数，`empty_barrier` 翻转，TMA 被唤醒。

---

## 第 23 段：Math 内层循环——等数据、读 scale（第 344–363 行）

```cpp
#pragma unroll kNumPipelineUnrolls
for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; ++ k_block_idx) {
    CUTE_TIE_DECL(get_pipeline(iter_idx ++), stage_idx, phase);
    full_barriers[stage_idx]->wait(phase);
```

**等 TMA 数据就绪**。第一次（`iter_idx=0, stage_idx=0, phase=0`）时 `wait(0)`，barrier 当前 parity 是 0，`0 == 0`，**阻塞**，直到 TMA 硬件搬完 32 KB 后 arrive，parity 翻到 1，`1 != 0`，被唤醒。

```cpp
    auto scale_a_0 = ptx::ld_shared(smem_sfa[stage_idx] + r_0);
    auto scale_a_1 = ptx::ld_shared(smem_sfa[stage_idx] + r_1);
    for (int i = 0; i < WGMMA::kNumAccum / 4; ++i)
        scales_b[i] = ptx::ld_shared(reinterpret_cast<float2*>(smem_sfb[stage_idx] + i * 8 + col_idx * 2));
```

**在 WGMMA 之前读完 scale**。注释里写得很清楚："all shared memory read must be prior to `warpgroup_arrive` to avoid next scheduled block polluting the results"——scale 必须在 WGMMA 之前读完，否则下一个 tile 的数据可能覆盖共享内存。

`r_0/r_1` 是该 lane 负责的两行，`col_idx` 决定读哪两列的 B scale。

---

## 第 24 段：WGMMA 发射（第 365–385 行）

```cpp
    for (uint32_t i = 0; i < WGMMA::kNumAccum; ++ i)
        ptx::warpgroup_fence_operand(accum[i]);
    ptx::warpgroup_arrive();
```

**编译器屏障**：告诉编译器 `accum` 会被异步指令读写，不要重排对它的访问。`warpgroup_arrive()` 标记 warpgroup 进入 WGMMA 区域。

```cpp
    for (uint32_t k = 0; k < BLOCK_K / WGMMA::K; ++ k) {
        auto desc_a = mma::sm90::make_smem_desc(smem_a[stage_idx] + math_wg_idx * WGMMA::M * BLOCK_K + k * WGMMA::K, 1);
        auto desc_b = mma::sm90::make_smem_desc(smem_b[stage_idx] + k * WGMMA::K, 1);
        WGMMA::wgmma(desc_a, desc_b, accum, k);
    }
```

`BLOCK_K / WGMMA::K = 128/32 = 4` 次。每次发射一条 WGMMA（64×BLOCK_N×32），在 128 个 K 元素的范围内做 FP8 局部累加，结果存在 `accum` 里。**这一步完全不涉及 scale 乘法**，保持 Tensor Core 最高吞吐。

```cpp
    ptx::warpgroup_commit_batch();
    for (uint32_t i = 0; i < WGMMA::kNumAccum; ++ i)
        ptx::warpgroup_fence_operand(accum[i]);
    ptx::warpgroup_wait<0>();
```

`commit_batch` 把 4 条 WGMMA 提交成一个 group，**不阻塞**。第二次 fence 确保后续读取看到 WGMMA 的结果。`wait<0>` **阻塞等待**所有已提交的 group 完成——这是整条流水线里唯一一个"阻塞等待计算"的点。

---

## 第 25 段：通知 empty barrier + Promotion（第 387–400 行）

```cpp
    empty_barrier_arrive(stage_idx);
```

**告诉 TMA"这个 stage 我用完了"**。放在 `wait<0>` 之后、Promotion 之前，是故意的：`wait<0>` 之后 `smem_a/b` 不再被 WGMMA 读取，TMA 可以安全覆写；Promotion 只读寄存器，不再碰共享内存，所以 TMA 可以在 Promotion 进行时就开始搬下一块数据。

```cpp
    for (uint32_t i = 0; i < WGMMA::kNumAccum / 4; ++ i) {
        const float &scale_b_0 = scales_b[i].x;
        const float &scale_b_1 = scales_b[i].y;
        final_accum[i * 4 + 0] += scale_a_0 * scale_b_0 * accum[i * 4 + 0];
        final_accum[i * 4 + 1] += scale_a_0 * scale_b_1 * accum[i * 4 + 1];
        final_accum[i * 4 + 2] += scale_a_1 * scale_b_0 * accum[i * 4 + 2];
        final_accum[i * 4 + 3] += scale_a_1 * scale_b_1 * accum[i * 4 + 3];
    }
}
```

**Promotion（第二级累加）**：把 `accum` 里的 FP8 局部和乘上 `scale_a × scale_b`，累加进 FP32 的 `final_accum`。每 4 个一组对应 2 行 × 2 列：`i*4+0` 是 `r_0` 行 `col_0` 列，`i*4+1` 是 `r_0` 行 `col_1` 列，`i*4+2` 是 `r_1` 行 `col_0` 列，`i*4+3` 是 `r_1` 行 `col_1` 列。

56 个 K 块走完，`final_accum` 就是该 tile 的完整 FP32 结果。

---

## 第 26 段：Epilogue——写回结果（第 402–431 行）

```cpp
    if (warp_idx % 4 == 0 and cute::elect_one_sync())
        cute::tma_store_wait<0>();
```

每个 warpgroup 的 leader Warp 等待上一次 TMA store 完成。`smem_d` 是所有 tile 共用的，如果上一个 tile 的 store 没完成就写新数据，会覆盖正在搬运的内容。

```cpp
    cutlass::arch::NamedBarrier::sync(128, math_wg_idx);
```
warpgroup 内 128 条线程同步，确保 leader 已经等到 store 完成，所有 lane 才继续往 `smem_d` 写。

```cpp
    const auto smem_d_0 = reinterpret_cast<float2*>(smem_d + r_0 * BLOCK_N + col_idx * 2);
    const auto smem_d_1 = reinterpret_cast<float2*>(smem_d + r_1 * BLOCK_N + col_idx * 2);
    for (auto i = 0; i < WGMMA::kNumAccum / 4; ++ i) {
        ptx::st_shared(smem_d_0 + i * 4, {final_accum[i * 4 + 0], final_accum[i * 4 + 1]});
        ptx::st_shared(smem_d_1 + i * 4, {final_accum[i * 4 + 2], final_accum[i * 4 + 3]});
    }
```

把 `final_accum` 写进共享内存的 `smem_d` 区域。`smem_d_0` 是 `r_0` 行的起始地址，`smem_d_1` 是 `r_1` 行的起始地址。

```cpp
    cute::tma_store_fence();
    cutlass::arch::NamedBarrier::sync(128, math_wg_idx);
```
`tma_store_fence()` 确保普通写的 `smem_d` 对 TMA 硬件可见。第二次 warpgroup 内同步，确保所有 lane 都写完了 `smem_d`。

```cpp
    if (warp_idx % 4 == 0 and cute::elect_one_sync()) {
        cute::SM90_TMA_REDUCE_ADD_2D::copy(
            &tensor_map_cd, smem_d_0, n_block_idx * BLOCK_N,
            current_group_idx * shape_m + m_block_idx * BLOCK_M + r_0);
        cute::tma_store_arrive();
    }
    __syncwarp();
}
```

leader Warp 的 1 条 lane 发起 TMA store，把 `smem_d` 写回全局内存。`REDUCE_ADD` 语义：如果多个 CTA 写同一位置，硬件做原子加（Normal 模式下退化成普通写）。`tma_store_arrive()` 不阻塞，下一轮 tile 的计算可以立刻开始。

---

## 第 27 段：兜底（第 433–438 行）

```cpp
#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        DG_DEVICE_ASSERT(false and "This kernel only support sm_90a");
#endif
}
```

非 SM90 架构编译时，只有 `(0,0)` 线程触发 device assert，提醒你"这个 kernel 只能在 Hopper 上跑"。

---

## 整份代码的骨架

| 阶段 | 谁在执行 | 核心动作 |
| :--- | :--- | :--- |
| **启动准备**（第 48–181 行） | 所有线程，部分只有 1 条 lane | 静态断言 → 算共享内存 → 预取 descriptor → 切分共享内存 → 初始化 barrier → `__syncthreads()` → 寄存器预算 → PDL 同步 → Scheduler 初始化 |
| **分岔**（第 190 / 302 行） | `warp_idx >= 8` 走 TMA，`< 8` 走 Math | TMA 释放寄存器到 24，Math 申请到 240 |
| **TMA 主循环**（第 199–290 行） | Warp 8 的 1 条 lane | 领 tile → 56 次 K 循环：等 empty → 发 4 条 TMA → `arrive_and_expect_tx` |
| **Math 主循环**（第 314–400 行） | Warp 0–7 的 256 条线程 | 领 tile → 56 次 K 循环：等 full → 读 scale → 4 条 WGMMA → `wait<0>` → `empty_barrier_arrive` → Promotion |
| **Epilogue**（第 402–431 行） | Math warpgroup + leader 发 TMA store | `final_accum` → `smem_d` → TMA store 写回全局内存 |

**一句话**：这是一个 persistent kernel，12 个 Warp 分成两组——TMA 组负责"喂料"，Math 组负责"粗算 + 精算"，两组通过 5 对 full/empty barrier 形成流水线，对 700 个 tile × 56 个 K 块持续运转。

如果哪一段你觉得还需要展开，指出来，我再针对那一段细讲。

---

[返回 Day 02](Day02-sm90_fp8_gemm_1d1d.md) ｜ [返回 DeepGEMM 专题](README.md)
