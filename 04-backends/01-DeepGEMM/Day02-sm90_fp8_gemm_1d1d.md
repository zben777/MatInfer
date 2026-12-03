# Day 02｜拆开 `sm90_fp8_gemm_1d1d.cuh`：362 行里的每个决定

> 前置：[Day 01](Day01-调用链.md) 停在第五层门口，这篇进门。
> 源码：[sm90_fp8_gemm_1d1d.cuh](https://github.com/deepseek-ai/DeepGEMM/blob/5081f8513af57e61696de4f4f04b0e707ffb503e/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d1d.cuh)，commit `5081f851`、v2.8.2。

**读法**：别按行号顺序读。按 kernel 的启动顺序读——契约 → 共享内存切分 → 线程分工 → 握手 → 主循环 → 收尾。六步走完，362 行就只剩细节。

![一块共享内存，两个 warp-group](../../assets/images/deepgemm/07-kernel-anatomy.svg)

## 一、先看契约：这份 kernel 只接一种活

五条 `DG_STATIC_ASSERT`（50–60 行）就是它的准入条件：

| 断言 | 在防什么 |
| --- | --- |
| `kNumTMAThreads == 128` | TMA warp-group 必须是 4 个 warp；发指令靠 `elect_one_sync` 选一个线程，粒度就是 warp-group |
| `BLOCK_K == 128` | scale 是"每 128 个通道一个"，块长必须和 scale 粒度对齐；跨两个 scale 数学就错了 |
| `kGemmType ∈ {Normal, KGroupedContiguous}` | M 分组要按 group 换 D 的行偏移，是另一套逻辑，不在这份代码里 |
| `cd_dtype_t == float` | 累加和 scale 都是 FP32；BF16 / FP8 输出走别的模板 |
| `BLOCK_M % WGMMA::M == 0` | WGMMA 的 M 固定 64，128 的块正好两个 warp-group 一人 64 行 |

还有一条不在断言里、但更硬的：host 端 `DG_HOST_ASSERT(c.has_value())`（`csrc/jit_kernels/impls/sm90_fp8_gemm_1d1d.hpp:84`）。**1D1D 永远带累加**——所以 kernel 里写回无条件用 `SM90_TMA_REDUCE_ADD_2D`。不是偷懒，是契约：`d` 里已经放着 host 拷进来的 `c`，这块结果要加上去。

参数分两类，别混：

| 类型 | 参数 | 谁定 |
| --- | --- | --- |
| 编译期常量 | `BLOCK_M/N/K`、`kSwizzleAMode/BMode`、`kNumStages`、`kNumTMAThreads/MathThreads`、`kNumTMAMulticast`、`SHAPE_*`（可为 0） | host 侧 `get_best_config` 搜完，JIT 拼进模板实参 |
| 运行期值 | `shape_m/n/k`、三个指针、5 个 TMA descriptor | host 直接传；`SHAPE_*` 非 0 时会被常量顶掉 |

`__launch_bounds__(kNumTMAThreads + kNumMathThreads, 1)` 的第二个参数 `1`：每 SM 只驻留一个 CTA。这是 persistent 的前提——`grid = num_sms`，一个 CTA 占一个 SM，常驻不走。

## 二、共享内存是一块手排的 arena

```cpp
extern __shared__ __align__(1024) uint8_t smem_buffer[];   // 92 行
```

为什么 1024：TMA 的 swizzle-128B 要求每个 stage 的基址落在 1024B 边界，否则 swizzle pattern 整体错位——读出来是"对的地址、错的行列"，还不报错。

切分顺序（图左半）：

1. tensor map（只有 KGroupedContiguous 才有，2 个 descriptor）
2. **D**：`BLOCK_M × BLOCK_N × 4B`
3. **A**：`kNumStages` 份 `BLOCK_M × BLOCK_K`
4. **B**：`kNumStages` 份 `BLOCK_N × BLOCK_K`
5. **SFA / SFB**：每 stage 一份，SFB 单独 128B 对齐（`ALIGNED_SMEM_SFB_SIZE_PER_STAGE`）
6. **barriers**：`full[kNumStages]` + `empty[kNumStages]`

拿 `BLOCK_M = BLOCK_N = BLOCK_K = 128`、`kNumStages = 4` 算一遍：

| 段 | 大小 |
| --- | --- |
| D | 128 × 128 × 4B = 64 KiB |
| A | 4 × 128 × 128 × 1B = 64 KiB |
| B | 4 × 128 × 128 × 1B = 64 KiB |
| SFA + SFB | 4 × 128 × 4B × 2 = 4 KiB |
| barriers | 8 × 8B = 64 B |
| **合计** | **≈ 196 KiB** |

H100 每 SM 上限 227 KiB 动态共享内存——196 KiB 放得下，余量不到 32 KiB。**这就是 BLOCK 不能再大一档的原因**：N 从 128 翻到 256，B 多 64 KiB、D 再多 64 KiB，总量直接冲到 326 KiB，爆掉。

D 放最前面还有个原因：它是 TMA store 的源，尺寸天然 1024 对齐，`SMEM_D_SIZE % 1024 == 0` 那条断言保的就是这个。

Tiling 的上限不是拍脑袋，是这块 arena 算出来的。`kNumStages` 也不是手调的，它是**容量反算出来的**：

```cpp
num_stages = std::min((smem_capacity - smem_extra) / smem_per_stage, kNumMaxStages);  // heuristics/sm90.hpp:180
```

这里 `smem_per_stage = A + B + SFA + SFB = 16384 + 16384 + 512 + 512 = 33792 B`，`smem_extra` 主要是 D（65536 B）加 barrier（256 B）。代进 `smem_capacity = 232448 B`：

```
(232448 − 65792) / 33792 ≈ 4.93  →  num_stages = 4
```

**"为什么不是 8"在这就算完了**：8 个 stage 要 8 × 33792 + 65792 = 336128 B，比容量多出 100 KiB 以上，装不下。上限是容量，不是 `kNumMaxStages = 16`。

## 三、线程不是"分工"，是两种生物

```cpp
const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
```

`warp_idx` 落在 `kNumMathThreads / 32` 之后的，是 TMA 组；之前的全是 math 组。两者跑的不是同一段代码，连寄存器预算都不一样：

| 组 | 寄存器 | 依据 |
| --- | --- | --- |
| TMA | 24（展开）/ 40（不展开） | `kNumTMARegisters` |
| Math | 240（展开）/ 232（不展开） | `kNumMathRegisters` |

`kNumPipelineUnrolls = (kGemmType == KGroupedContiguous ? 0 : kNumStages)`：Normal 下 K 循环按 stage 数完全展开，代码变大，TMA 组的寄存器就从 40 压到 24，把余量让给 math。这是个纯资源交易——**展开换 ILP，代价是寄存器**。

TMA 组 128 个线程里，真正发指令的只有 `elect_one_sync()` 选出来的那一个。剩下 127 个不是干活，是让 warp-group 的调度和寄存器分配成立。

用 `__shfl_sync` 读 `warp_idx` 是个小技巧：让 nvcc 把它放进 uniform register（全线程同值），省普通寄存器。`math_wg_idx` 同理。

## 四、barrier 的账本：一个靠字节，一个靠人头

```cpp
full_barriers[i]->init(1);
empty_barriers[i]->init(kNumTMAMulticast * kNumMathThreads / 32);
```

两个数字，两种语义：

- **full = 1**：`full` 的完成不靠 arrive 计数，靠 `arrive_and_expect_tx(字节数)` 记的账。只有 1 个线程发 TMA、也只有它会 arrive，所以 init 给 1。四段传输（SFA / SFB / A / B）共用一个 barrier，字节数一次加总——第 235 行把四个 size 加起来传进去，就是这个原因。
- **empty = multicast × math warp 数**：cluster 里每个 CTA 的每个 math warp 都要 arrive 一次，生产者才敢覆盖这个 stage。multicast 因子是因为一次 TMA 写进了 cluster 内多个 CTA 的 smem，那些 CTA 的消费者都得表态。

初始化完必须 `fence_barrier_init()`，再 `cluster_sync_with_relaxed_arrive()` 或 `__syncthreads()`——barrier 在 async proxy 里被用，不 fence 的话正常内存模型看不见。

## 五、PDL：为什么第一件事是"等上一个 kernel"

```cpp
cudaGridDependencySynchronize();   // 157 行
```

Day 01 讲过 scale 要单独做一次布局转换，那是**另一个 kernel**，和 GEMM 在同一个 stream 上。PDL（programmatic dependent launch）允许 GEMM 提前启动、先把 SM 占住、把 descriptor 预取完，但**读 scale 之前必须确认前一个 kernel 写完了**。这一行就是那道栅栏。

收益：省掉一次完整的 kernel 边界（launch 延迟 + teardown），在 decode 这种小 kernel 连发的场景里很可观。

注意它的位置在 scheduler 构造之后、主循环之前，不是函数第一行——能提前做的事（prefetch descriptor、算 smem 指针、初始化 barrier）全做完了才等。

## 六、主循环只有两层

**外层：领块。**

```cpp
while (scheduler.get_next_block(m_block_idx, n_block_idx)) { ... }
```

`next_block_idx = (++iter) * kNumSMs + blockIdx.x`（`scheduler/gemm.cuh:186`）。第 i 轮，每个 CTA 领第 `i × SM数 + 自己的编号` 块。这个编号方式让同一轮里所有 SM 领到连续块，L2 上互相喂；跨轮又天然错开。

**内层：K 块。**

```cpp
const auto get_pipeline = [=](const uint32_t& iter_idx) -> cute::tuple<uint32_t, uint32_t> {
    return {iter_idx % kNumStages, (iter_idx / kNumStages) & 1};
};
```

返回 `{stage, phase}`：

- `stage` = 第几个缓冲槽（`iter % kNumStages`）
- `phase` = 这个槽被用到第几圈（`(iter / kNumStages) & 1`）

**两个都要算，少一个就死锁。** 环形缓冲复用槽位时，barrier 本身记不住"这是第几圈"，只能靠 phase 翻转区分"上一圈的空"和"这一圈的空"。所以生产者 `empty.wait(phase ^ 1)`、消费者 `full.wait(phase)`，等的都是特定圈次的信号。

## 七、生产者：4 条 TMA，一次记账

一个 stage 的完整动作（221–235 行）：

1. `empty_barriers[stage]->wait(phase ^ 1)` —— 先确认消费者用完了
2. 发 4 条 TMA：**SFA → SFB → A → B**
3. `arrive_and_expect_tx(A + B + SFA + SFB)` —— 一次记账

scale 在前、数据在后，不是因为依赖，是代码这么写的；四条传输挂在同一个 barrier 上，完成顺序无关。

**multicast 不是无条件的。** `is_tma_multicast_valid(m_block_idx)` 会检查：N 方向块数不能被 multicast 整除、或 peer CTA 越界时，退化成单播。

**grouped 的热替换。** KGroupedContiguous 每个 group 的 K 不同，换 group 就得换 A/B 的全局基址和内维 stride。做法是：改 smem 里的 descriptor → `tma_desc_commit_group` / `tma_desc_wait_group` → 写回 gmem → `tensor_map_release_gpu` → 立刻 `acquire`。中间那对 wait 是防止还有在飞的 TMA 在用旧 descriptor。

## 八、消费者：64 个累加器的坐标

`kNumAccum = WGMMA::M × N / 128 = 64 × BLOCK_N / 128`（`mma/sm90.cuh:29`）。`BLOCK_N = 128` → 每线程 64 个 float。

```cpp
const auto row_idx = lane_idx / 4, col_idx = lane_idx % 4;
const auto r_0 = warp_idx * 16 + row_idx, r_1 = r_0 + 8;
```

拆开算：

- 一个 warp 32 线程：`lane_idx / 4` 给行偏移 0–7，`+8` 得第二行 → 一个 warp 管 **16 行**
- `warp_idx × 16` → 8 个 math warp 覆盖 **128 行**
- `lane_idx % 4` 给列组，每线程 2 列（一个 `float2`），4 个 lane 拼成 8 列
- 列方向 16 组 × 8 列 = **128 列**

于是每线程 2 行 × 32 列 = **64 个累加器**。这套坐标不是随便定的，是 WGMMA 的 fragment 布局：硬件规定 lane 与行列的对应，摆错一格结果就错，而且不报错。

**先读 scale，再 `warpgroup_arrive`。** 代码注释说得很清楚：所有 smem 读必须在 `warpgroup_arrive` 之前完成，否则下一个被调度的 block 会污染结果。scale 是读到寄存器里的普通 `ld.shared`，A/B 的读取是 WGMMA 内部的异步搬运——两者不在一个时序域里。

## 九、WGMMA：4 条指令、一个 commit、一次 wait

`BLOCK_K / WGMMA::K = 128 / 32 = 4` → 每个 K 块发 4 条 `wgmma.m64nNk32`。

```cpp
auto desc_a = make_smem_desc(smem_a[stage] + math_wg_idx * WGMMA::M * BLOCK_K + k * WGMMA::K, 1);
auto desc_b = make_smem_desc(smem_b[stage] + k * WGMMA::K, 1);
```

- A 的偏移带 `math_wg_idx × 64 × 128`：两个 warp-group 各吃 A 的 64 行，谁也不碰谁
- B 的偏移只有 `k × 32`：B 被所有 math warp 共享，没人切它

发射序列一步都不能省：

```
fence_operand × 64  →  warpgroup_arrive (wgmma.fence)  →  4 条 wgmma
→  commit_batch  →  fence_operand × 64  →  warpgroup_wait<0>
```

- `fence_operand`：告诉编译器这 64 个寄存器会被异步指令读写，禁止重排或复用
- `wait<0>`：等到没有未完成的 group。**因为紧接着就要 `empty_barrier_arrive` 把 stage 还给生产者**——不 wait 就还，TMA 立刻覆盖正在被 WGMMA 读的 A/B
- `wgmma(desc_a, desc_b, accum, k)` 第 4 个参数是 `scale_d`：`k == 0` 覆盖、`k > 0` 累加。循环变量顺手当布尔用

## 十、scale 提升：2×2 外积

```cpp
final_accum[i*4+0] += scale_a_0 * scale_b_0 * accum[i*4+0];
final_accum[i*4+1] += scale_a_0 * scale_b_1 * accum[i*4+1];
final_accum[i*4+2] += scale_a_1 * scale_b_0 * accum[i*4+2];
final_accum[i*4+3] += scale_a_1 * scale_b_1 * accum[i*4+3];
```

一个线程连续的 4 个累加器，正好是 `(r_0, c)(r_0, c+1)(r_1, c)(r_1, c+1)`——2 行 × 2 列。所以 4 条乘加就是一次小外积。

两个"为什么"：

**为什么不在 WGMMA 里乘？** WGMMA 的输入只有 A/B 两个 smem descriptor，没有"每行一个 scale"的输入口。Tensor Core 只做矩阵乘，缩放只能在累加之后补。

**为什么累加到 `final_accum` 而不是直接改 `accum`？** WGMMA 是累加式指令，`accum` 在同一个 K 块内跨 4 条指令累加。如果就地乘 scale，下一块的第一条 wgmma 会把已经缩放过的值再累一次，等于乘了两遍。所以每块算完立刻"提纯"到 `final_accum`，`accum` 保持原始部分和。

这也解释了 1D1D 的结论：**scale 粒度是逐行 / 逐列，提升必须逐元素做**。换成 1D2D（每 128×128 块一个 scale），这里就退化成两次乘法，代码明显不同。

## 十一、收尾：smem 中转 + reduce-add

四步：

1. `tma_store_wait<0>()` —— 等上一块的 store 读完 `smem_d`（只有 `warp_idx % 4 == 0` 的线程做）
2. `NamedBarrier::sync(128, math_wg_idx)` —— 每个 warp-group 内部对齐
3. `final_accum` 写成 `float2` 落到 `smem_d` 的 `r_0` / `r_1` 两行
4. `tma_store_fence()` → 再同步一次 → `SM90_TMA_REDUCE_ADD_2D::copy(...)`

写回坐标：

```cpp
&tensor_map_cd, smem_d_0,
n_block_idx * BLOCK_N,
current_group_idx * shape_m + m_block_idx * BLOCK_M + r_0
```

行坐标里的 `current_group_idx * shape_m` 是 grouped 的痕迹：D 在显存里是 `[G, M, N]` 展平的，group 之间靠 M 维偏移。

**为什么是 reduce-add 而不是普通 store**：回到第一节的契约——`d` 里已经放着 `c`（host 端 `d.copy_(c)`），这块要加上去。用 reduce-add 省掉"读 d → 加 → 写 d"的一趟往返，加法在 TMA 引擎里做。

## 十二、这份 kernel 为什么只有 362 行

数一下真正做计算的代码：4 条 `wgmma`。其余全是搬运、同步、边界。

这不是写得啰嗦，是 Hopper 上高性能 GEMM 的真实构成：

- 搬运要绕开 CPU：TMA descriptor、multicast、swizzle
- 同步要精确到 warp-group：full / empty、phase、named barrier
- 边界要处理：group 切换、multicast 退化、peer CTA 生死

**写 kernel 的时间，大部分花在"让计算单元不闲着"，不是花在计算上。**

## 下一步

Day 03 接着算 Tiling：`BLOCK_M/N/K` 为什么停在 128、算术强度怎么随 block 尺寸变、K 不齐时 grouped 怎么处理。已有的 [CTA Tiling](../../05-kernel-engineering/deepgemm/cta-tiling.md) 从 FLOP/B 起手，正好接上。

[返回 DeepGEMM 专题](README.md) · [Day 01：调用链](Day01-调用链.md)

## 附录：逐段对照

| 位置 | 内容 | 容易看漏的点 |
| --- | --- | --- |
| 50–60 | 五条 static assert | `BLOCK_K == 128` 由 scale 粒度决定，不是性能调参 |
| 68–78 | smem 尺寸常量 | `ALIGNED_SMEM_SFB_SIZE_PER_STAGE` 单独对齐 128B |
| 96 / 102 | arena 起点与 D | `__align__(1024)` 服务 swizzle-128B |
| 127–147 | 载入 tensor map、初始化 barrier、同步 | full 靠字节、empty 靠人头；初始化后必须 fence |
| 150–157 | 展开预算 + PDL | 展开换 ILP，TMA 组寄存器 40 → 24 |
| 164 | `get_pipeline` | stage 与 phase 必须成对使用 |
| 177 | TMA 领块循环 | 整段只有 1 个线程在执行 |
| 182 | multicast 合法性 | 边界块退化为单播 |
| 196 | grouped 热替换 | commit / wait 防在飞 TMA 用旧描述符 |
| 221–235 | 一个 stage 的生产 | 4 条 TMA 共用一个 barrier，字节一次加总 |
| 257 / 267 | math 领块 + 累加器声明 | 每线程 64 个 float |
| 270 | 归还 empty 的 lambda | multicast 下按 lane 指定目标 CTA |
| 282–294 | 等 full + 读 scale | 必须在 `warpgroup_arrive` 之前 |
| 296–311 | WGMMA 发射 + wait | 第 4 个参数兼作 `scale_d` |
| 316–325 | 2×2 提升 | 累加到 `final_accum`，不改 `accum` |
| 328–355 | epilogue | 两道 named barrier + reduce-add |
