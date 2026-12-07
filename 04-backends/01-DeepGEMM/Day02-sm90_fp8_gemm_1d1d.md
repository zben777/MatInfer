# Day 02｜拆开 `sm90_fp8_gemm_1d1d.cuh`：362 行里的每个决定

> 前置：[Day 01](Day01-调用链.md) 停在第五层门口，这篇进门。
> 源码：[sm90_fp8_gemm_1d1d.cuh](https://github.com/deepseek-ai/DeepGEMM/blob/5081f8513af57e61696de4f4f04b0e707ffb503e/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d1d.cuh)，commit `5081f851`、v2.8.2。

**读法**：别按行号顺序读。按 kernel 的启动顺序读——契约 → 共享内存切分 → 线程分工 → 握手 → 主循环 → 收尾。六步走完，362 行就只剩细节。

![一块共享内存，两个 warp-group](../../assets/images/deepgemm/07-kernel-anatomy.svg)

## 〇、先把这个例子算清楚：2536 × 4096 × 7168

后面每一节都要落到具体数字，所以先把账做平。

例子：`A[2536, 7168]` FP8 激活、`B[4096, 7168]` FP8 权重，NT 布局（两边都是 K-major），`C`/`D` 是 FP32。H100 / H800，132 个 SM。

**配置不是我挑的，是 heuristics 枚举出来的。** 候选规则写在 `csrc/jit_kernels/heuristics/sm90.hpp:20-64`：

| 参数 | 候选从哪来 | 本例取值 |
| --- | --- | --- |
| `BLOCK_M` | `{64, 128}`；只有非 FP32 输出才追加 256 | 128 |
| `BLOCK_N` | 1D1D + FP32 输出特殊：先塞一个 16，再从 **24 起、步长 16、到 160 止** | 120 |
| `BLOCK_K` | `128 × 8 / mma_k_bits`，FP8 下恒为 128 | 128 |
| `kNumStages` | 共享内存容量反算（第二节） | 5 |

注意 `BLOCK_N` 这一行：24、40、56 …… 152，**128 不在候选里**（`24 + 16k` 凑不出 128）。所以看到 1D1D 的 `block_n = 128` 就该警觉——那多半是文档里的示意值，不是真跑出来的配置。这也是为什么代码里那些魔数（`i * 8`、`i * 4`）看着别扭。

本例题下的块数：

| 维度 | 算式 | 结果 |
| --- | --- | --- |
| M 方向 | `ceil(2536 / 128)` | **20** 块，最后一块只有 104 行 |
| N 方向 | `ceil(4096 / 120)` | **35** 块，最后一块只有 16 列 |
| K 方向 | `7168 / 128` | **56** 块，整除，没有尾巴 |
| 输出 tile | `20 × 35` | **700** |
| 132 SM 怎么分 | `700 = 132 × 5 + 40` | 40 个 CTA 领 **6** 块，92 个领 **5** 块 |
| 全 kernel K 迭代 | `700 × 56` | **39,200** 次 |

K 取 7168 是有意为之：`7168 = 56 × 128`，一块不多一块不少。M 和 N 就没这么幸运，各有尾巴——**尾部怎么不出错，是这份 kernel 必须回答的问题**，第六、十一节会回到这里。

还有一笔隐形成本：实际算的是 `2560 × 4200` 而不是 `2536 × 4096`，padding 让 3.5% 的算力做的是零。

## 一、先看契约：这份 kernel 只接一种活

五条 `DG_STATIC_ASSERT`（50–60 行）就是它的准入条件：

| 断言 | 在防什么 |
| --- | --- |
| `kNumTMAThreads == 128` | TMA warp-group 必须是 4 个 warp；发指令靠 `elect_one_sync` 选一个线程，粒度就是 warp-group |
| `BLOCK_K == 128` | scale 是"每 128 个通道一个"，块长必须和 scale 粒度对齐；跨两个 scale 数学就错了 |
| `kGemmType ∈ {Normal, KGroupedContiguous}` | M 分组要按 group 换 D 的行偏移，是另一套逻辑，不在这份代码里 |
| `cd_dtype_t == float` | 累加和 scale 都是 FP32；BF16 / FP8 输出走别的模板 |
| `BLOCK_M % WGMMA::M == 0` | WGMMA 的 M 固定 64，本例 128 的块正好两个 warp-group 一人 64 行 |

`BLOCK_K == 128` 落到本例：K = 7168 正好 56 个整块，最后一个 stage 不会出现"半块"。换成 K = 7192 就得多出 24，那 24 个元素要靠 TMA 越界补零兜住——不是不行，只是算出来的冗余部分得靠写回时裁掉。

还有一条不在断言里、但更硬的：host 端 `DG_HOST_ASSERT(c.has_value())`（`csrc/jit_kernels/impls/sm90_fp8_gemm_1d1d.hpp:84`）。**1D1D 永远带累加**——所以 kernel 里写回无条件用 `SM90_TMA_REDUCE_ADD_2D`。不是偷懒，是契约：`d` 里已经放着 host 拷进来的 `c`，这块结果要加上去。

参数分两类，别混：

| 类型 | 参数 | 谁定 |
| --- | --- | --- |
| 编译期常量 | `BLOCK_M/N/K`、`kSwizzleAMode/BMode`、`kNumStages`、`kNumTMAThreads/MathThreads`、`kNumTMAMulticast`、`SHAPE_*`（可为 0） | host 侧 `get_best_config` 搜完，JIT 拼进模板实参 |
| 运行期值 | `shape_m/n/k`、三个指针、5 个 TMA descriptor | host 直接传；`SHAPE_*` 非 0 时会被常量顶掉 |

本例 `shape_m/n/k = 2536/4096/7168` 是运行期传的（`SHAPE_*` 走 0），因为这三个数在编译期没被钉死——同一次 JIT 编译的 kernel 要能复用到别的 shape 上。

`__launch_bounds__(kNumTMAThreads + kNumMathThreads, 1)` 的第二个参数 `1`：每 SM 只驻留一个 CTA。这是 persistent 的前提——`grid = num_sms`（本例 132），一个 CTA 占一个 SM，常驻不走。

## 二、共享内存是一块手排的 arena

```cpp
extern __shared__ __align__(1024) uint8_t smem_buffer[];   // 92 行
```

为什么 1024：TMA 的 swizzle-128B 要求每个 stage 的基址落在 1024B 边界，否则 swizzle pattern 整体错位——读出来是"对的地址、错的行列"，还不报错。

切分顺序（图左半）：

1. tensor map（只有 KGroupedContiguous 才有，2 个 descriptor；本例 0 字节）
2. **D**：`BLOCK_M × BLOCK_N × 4B`
3. **A**：`kNumStages` 份 `BLOCK_M × BLOCK_K`
4. **B**：`kNumStages` 份 `BLOCK_N × BLOCK_K`
5. **SFA / SFB**：每 stage 一份，SFB 单独 128B 对齐（`ALIGNED_SMEM_SFB_SIZE_PER_STAGE`）
6. **barriers**：`full[kNumStages]` + `empty[kNumStages]`

用本例的 `128 × 120 × 128`、`kNumStages = 5` 算一遍：

| 段 | 算式 | 大小 |
| --- | --- | --- |
| D | `128 × 120 × 4B` = 61,440 | 60.0 KiB |
| A | `5 × 128 × 128 × 1B` = 81,920 | 80.0 KiB |
| B | `5 × 120 × 128 × 1B` = 76,800 | 75.0 KiB |
| SFA | `5 × 128 × 4B` = 2,560 | 2.5 KiB |
| SFB | `5 × 512B`（`480 → 512` 对齐）= 2,560 | 2.5 KiB |
| barriers | 预留 `16 × 8 × 2` = 256 | 0.25 KiB |
| **合计** | **225,536 B** | **220.25 KiB** |

H100/H800 每 SM 上限 `smem_capacity = 232448`（227 KiB，`heuristics/sm90.hpp:14`）。220.25 KiB 放得下，**余量只剩 6.75 KiB**——这台机器被榨得很干。

D 放最前面有个额外好处：它是 TMA store 的源，`128 × 120 × 4 = 61440` 天然是 1024 的整数倍，`SMEM_D_SIZE % 1024 == 0` 那条断言保的就是这个。要是 `BLOCK_N` 选了个让 D 不落在 1024 边界的值，这条断言会当场拦下来。

`kNumStages = 5` 不是手调的，是**容量反算出来的**：

```cpp
num_stages = std::min((smem_capacity - smem_extra) / smem_per_stage, kNumMaxStages);  // heuristics/sm90.hpp:180
```

代进去：

```
smem_per_stage = A + B + SFA + SFB = 16384 + 15360 + 512 + 512 = 32768 B
smem_extra     = D + barriers        = 61440 + 256            = 61696 B
(232448 − 61696) / 32768 = 5.21  →  num_stages = 5
```

**"为什么不是 6"在这就算完了**：`6 × 32768 + 61696 = 258,304 B`，比 232 KiB 上限多出 25 KiB，装不下。

`BLOCK_N` 再往上走也不是"爆不爆"的问题，是**流水线变浅**：

| `BLOCK_N` | `smem_per_stage` | 反算 stages | 含义 |
| --- | --- | --- | --- |
| 120（本例） | 32,768 B | 5 | 五级流水，最深处 |
| 136 | 34,816 B | 4 | 深一级计算换浅一级搬运 |
| 152（候选上限） | 36,992 B | 4 | 一样是 4 级，A/B 更占地方 |

所以真正的权衡是"块大好算、还是流水深好等"。heuristics 用 L1/L2 周期模型 + `wave_efficiency` 打分来决，不是靠容量一刀切。

## 三、线程不是"分工"，是两种生物

```cpp
const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
```

本例 `kNumTMAThreads = 128`、`kNumMathThreads = 256`（`block_m > 64` 才有 256），一个 CTA **384 个线程 = 12 个 warp**：

| warp | 角色 |
| --- | --- |
| 0 – 7 | math，两个 warp-group（`math_wg_idx = 0 / 1`），各管 64 行 |
| 8 | TMA，**只有 lane 0 真正发指令** |
| 9 | 只负责初始化 barrier |
| 10 – 11 | 基本空转，凑齐 warp-group 的 128 线程 |

`warp_idx` 落在 `kNumMathThreads / 32 = 8` 之后的走 TMA 分支，之前的全走 math。两者跑的不是同一段代码，连寄存器预算都不一样：

| 组 | 寄存器 | 依据 |
| --- | --- | --- |
| TMA | 24（展开）/ 40（不展开） | `kNumTMARegisters` |
| Math | 240（展开）/ 232（不展开） | `kNumMathRegisters` |

`kNumPipelineUnrolls = (kGemmType == KGroupedContiguous ? 0 : kNumStages)`：Normal 下 K 循环按 stage 数完全展开（本例 `#pragma unroll 5`），代码变大，TMA 组的寄存器就从 40 压到 24，把余量让给 math。这是个纯资源交易——**展开换 ILP，代价是寄存器**。

TMA 组 128 个线程里，真正发指令的只有 `elect_one_sync()` 选出来的那一个。剩下 127 个不是干活，是让 warp-group 的调度和寄存器分配成立。

用 `__shfl_sync` 读 `warp_idx` 是个小技巧：让 nvcc 把它放进 uniform register（全线程同值），省普通寄存器。`math_wg_idx` 同理。

## 四、barrier 的账本：一个靠字节，一个靠人头

```cpp
full_barriers[i]->init(1);
empty_barriers[i]->init(kNumTMAMulticast * kNumMathThreads / 32);
```

两个数字，两种语义：

- **full = 1**：`full` 的完成不靠 arrive 计数，靠 `arrive_and_expect_tx(字节数)` 记的账。只有 1 个线程发 TMA、也只有它会 arrive，所以 init 给 1。本例四段传输（SFA 512 + SFB 512 + A 16384 + B 15360 = **32,768 B**）共用一个 barrier，字节数一次加总。
- **empty = multicast × math warp 数**：本例 `1 × 256 / 32 = 8`，即 8 个 math warp 各 arrive 一次，生产者才敢覆盖这个 stage。multicast 因子是因为一次 TMA 写进了 cluster 内多个 CTA 的 smem，那些 CTA 的消费者都得表态——cluster 2 时这里就变成 16。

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

`next_block_idx = (++iter) * kNumSMs + blockIdx.x`（`scheduler/gemm.cuh:186`，`current_iter` 从 `-1` 起）。

落到本例，700 个 tile 分 6 轮发完：

| 轮次 | 领到块的 CTA | 发出块数 |
| --- | --- | --- |
| 0 – 4 | 全部 132 个 | 660 |
| 5 | 只有 `blockIdx.x < 40` | 40 |

于是 `blockIdx 0–39` 各领 6 块，`40–131` 各领 5 块。**没有"第二轮再补"之类的收尾逻辑，领不到就是 `get_next_block` 返回 false，CTA 干净退出。**

这个编号方式让同一轮里所有 SM 领到连续块，L2 上互相喂；跨轮又天然错开。

**内层：K 块。**

```cpp
const auto get_pipeline = [=](const uint32_t& iter_idx) -> cute::tuple<uint32_t, uint32_t> {
    return {iter_idx % kNumStages, (iter_idx / kNumStages) & 1};
};
```

返回 `{stage, phase}`：

- `stage` = 第几个缓冲槽（`iter % 5`，本例 0–4）
- `phase` = 这个槽被用到第几圈（`(iter / 5) & 1`）

**两个都要算，少一个就死锁。** 环形缓冲复用槽位时，barrier 本身记不住"这是第几圈"，只能靠 phase 翻转区分"上一圈的空"和"这一圈的空"。所以生产者 `empty.wait(phase ^ 1)`、消费者 `full.wait(phase)`，等的都是特定圈次的信号。

还有个容易忽略的点：`iter_idx` 是 **kernel 级单调递增**，跨 tile 不重置。所以上一个 tile 的第 56 次迭代和下一个 tile 的第 0 次迭代，在 `stage / phase` 上是连续的——不用在每个 tile 开头重新对齐流水线。本例每个 tile 有 56 次迭代，`56 % 5 = 1`，所以下一个 tile 的起始 `stage` 是上一 tile 结束时的下一个槽，不是回到 0。

**尾部块在这层看不到任何特殊处理。** M 的最后一块只有 104 行、N 的最后一块只有 16 列，代码里没有 `if (m_idx + BLOCK_M > shape_m)` 之类的分支。越界全靠 TMA 的 OOB 语义：load 时越界部分补零，算出来的垃圾行在 store 时被 TMA 裁掉。**正确性不是靠分支保的，是靠搬运原语的边界行为保的**——这是 TMA 时代和手写 `ld.global` 时代最大的写法差异。

## 七、生产者：4 条 TMA，一次记账

一个 stage 的完整动作（221–235 行）：

1. `empty_barriers[stage]->wait(phase ^ 1)` —— 先确认消费者用完了
2. 发 4 条 TMA：**SFA → SFB → A → B**
3. `arrive_and_expect_tx(A + B + SFA + SFB)` —— 一次记账，本例 32,768 B

四条传输挂在同一个 barrier 上，完成顺序无关。注意 A/B 的模板实参是 `<BLOCK_K, BLOCK_M>` 而不是 `<BLOCK_M, BLOCK_K>`：

```cpp
tma::copy<BLOCK_K, BLOCK_M, kSwizzleAMode>(tensor_map_a_ptr, &full_barrier, smem_a[stage], k_idx, m_idx, ...);
tma::copy<BLOCK_K, BLOCK_N, kSwizzleBMode>(tensor_map_b_ptr, &full_barrier, smem_b[stage], k_idx, n_idx, ...);
```

`tma::copy<BLOCK_INNER, BLOCK_OUTER>` 的第一个参数是**内维**。host 端那张断言说明了一切：`major_a == Major::K and major_b == Major::K`。A 是 `[2536, 7168]` 行主序、K 连续，所以内维是 K。B 同理。

本节的量：

| 量 | 算式 | 结果 |
| --- | --- | --- |
| 每 stage 搬运 | 512 + 512 + 16384 + 15360 | 32,768 B |
| 每 tile TMA 指令 | `56 × 4` | 224 条 |
| 全 kernel TMA 指令 | `700 × 224` | 156,800 条 |

**multicast 不是无条件的。** `is_tma_multicast_valid(m_block_idx)` 会检查：cluster 内块数不足、或 peer CTA 越界时，退化成单播。本例 N 方向只有 35 块（奇数），cluster 2 下第一组和第二组的块数会对不齐，调度器里那段 `num_blocks_in_group % 2 != 0` 的调整就是干这个的。

**grouped 的热替换。** KGroupedContiguous 每个 group 的 K 不同，换 group 就得换 A/B 的全局基址和内维 stride。做法是：改 smem 里的 descriptor → `tma_desc_commit_group` / `tma_desc_wait_group` → 写回 gmem → `tensor_map_release_gpu` → 立刻 `acquire`。中间那对 wait 是防止还有在飞的 TMA 在用旧 descriptor。

## 八、消费者：60 个累加器的坐标

`kNumAccum = WGMMA::M × N / 128 = 64 × BLOCK_N / 128`（`mma/sm90.cuh:29`）。

本例：

```
64 × 120 / 128 = 60
```

所以每线程 **60 个 float 累加器**，不是常见的 64。这个数不是整数巧合——`BLOCK_N` 是 8 的倍数，`64 × BLOCK_N / 128 = BLOCK_N / 2`，永远是 4 的倍数，所以下面那个 `/ 4` 分组才站得住。

```cpp
const auto row_idx = lane_idx / 4, col_idx = lane_idx % 4;
const auto r_0 = warp_idx * 16 + row_idx, r_1 = r_0 + 8;
```

拆开算（一个 warp-group 128 线程、管 64 行 × 120 列）：

- 一个 warp 32 线程：`lane_idx / 4` 给行偏移 0–7，`+8` 得第二行 → 一个 warp 管 **16 行**
- `warp_idx × 16` → 4 个 warp 覆盖 **64 行**（一个 warp-group）
- `lane_idx % 4` 给列组，每线程 2 列（一个 `float2`），4 个 lane 拼成 8 列
- 列方向 15 组 × 8 列 = **120 列**

于是每线程 2 行 × 30 列 = **60 个累加器**：`2 × 30 = 60`。

代码里那两个魔数现在有解释了：

```cpp
scales_b[i] = ptx::ld_shared(reinterpret_cast<float2*>(smem_sfb[stage_idx] + i * 8 + col_idx * 2));
```

`i * 8` 的 8 = 一组 8 列，`i` 从 0 到 14（`kNumAccum / 4 = 15`），`15 × 8 = 120` 正好铺满 `BLOCK_N`。**这两个数不是从 128 推出来的，是从"每 warp 8 列、共 15 组"推出来的**，所以换 `BLOCK_N` 时它们自动跟着变。

这套坐标不是随便定的，是 WGMMA 的 fragment 布局：硬件规定 lane 与行列的对应，摆错一格结果就错，而且不报错。

**先读 scale，再 `warpgroup_arrive`。** 代码注释说得很清楚：所有 smem 读必须在 `warpgroup_arrive` 之前完成，否则下一个被调度的 block 会污染结果。scale 是读到寄存器里的普通 `ld.shared`，A/B 的读取是 WGMMA 内部的异步搬运——两者不在一个时序域里。

## 九、WGMMA：4 条指令、一个 commit、一次 wait

```cpp
BLOCK_K / WGMMA::K = 128 / 32 = 4
```

每个 K 块发 4 条 `wgmma.m64n120k32`。

```cpp
auto desc_a = make_smem_desc(smem_a[stage] + math_wg_idx * WGMMA::M * BLOCK_K + k * WGMMA::K, 1);
auto desc_b = make_smem_desc(smem_b[stage] + k * WGMMA::K, 1);
```

- A 的偏移带 `math_wg_idx × 64 × 128`：两个 warp-group 各吃 A 的 64 行（warp-group 0 管第 0–63 行，1 管第 64–127 行），谁也不碰谁
- B 的偏移只有 `k × 32`：B 被两个 warp-group 共享，没人切它

本节的量：

| 量 | 算式 | 结果 |
| --- | --- | --- |
| 每 warp-group 每迭代 | `128 / 32` | 4 条 |
| 每 warp-group 每 tile | `56 × 4` | 224 条 |
| 每 tile（两个 warp-group） | `2 × 224` | 448 条 |
| 全 kernel | `700 × 448` | 313,600 条 |

发射序列一步都不能省：

```
fence_operand × 60  →  warpgroup_arrive (wgmma.fence)  →  4 条 wgmma
→  commit_batch  →  fence_operand × 60  →  warpgroup_wait<0>
```

（本例 60 个累加器，所以 fence 是 60 次，不是 64 次。）

- `fence_operand`：告诉编译器这 60 个寄存器会被异步指令读写，禁止重排或复用
- `wait<0>`：等到没有未完成的 group。**因为紧接着就要 `empty_barrier_arrive` 把 stage 还给生产者**——不 wait 就还，TMA 立刻覆盖正在被 WGMMA 读的 A/B
- `wgmma(desc_a, desc_b, accum, k)` 第 4 个参数是 `scale_d`：`k == 0` 覆盖、`k > 0` 累加。循环变量顺手当布尔用

## 十、scale 提升：15 次 2×2 外积

```cpp
final_accum[i*4+0] += scale_a_0 * scale_b_0 * accum[i*4+0];
final_accum[i*4+1] += scale_a_0 * scale_b_1 * accum[i*4+1];
final_accum[i*4+2] += scale_a_1 * scale_b_0 * accum[i*4+2];
final_accum[i*4+3] += scale_a_1 * scale_b_1 * accum[i*4+3];
```

一个线程连续的 4 个累加器，正好是 `(r_0, c)(r_0, c+1)(r_1, c)(r_1, c+1)`——2 行 × 2 列。所以 4 条乘加就是一次小外积，循环跑 `60 / 4 = 15` 次。

`st_shared` 那边用 `i * 4` 也是同一个 4：`smem_d_0 + i*4` 是 4 个 `float2` = 8 个 float = 8 列，15 × 8 = 120，正好一行的宽度。

本节的量：

| 量 | 算式 | 结果 |
| --- | --- | --- |
| 每次 promotion 的外积数 | `60 / 4` | 15 |
| 每 tile 的 promotion 次数 | 56 | 56 |
| 每线程每 tile 乘加 | `56 × 60` | 3,360 |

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

**这里有个 host 端的伏笔**：`store_block_m = wgmma_m = 64`（`heuristics/sm90.hpp:129`，注释写着 "1D1D kernel will do single warp-group stores"）。所以写回不是一次搬 128 行，而是**两个 warp-group 各搬自己的 64 行**——warp 0 的起始行是 `r_0 = 0`，warp 4 的起始行是 `r_0 = 64`。D 的 tensor map 高度也是 64，不是 `BLOCK_M`。

写回坐标：

```cpp
&tensor_map_cd, smem_d_0,
n_block_idx * BLOCK_N,
current_group_idx * shape_m + m_block_idx * BLOCK_M + r_0
```

行坐标里的 `current_group_idx * shape_m` 是 grouped 的痕迹：D 在显存里是 `[G, M, N]` 展平的，group 之间靠 M 维偏移。本例是 Normal，这一项恒为 0。

**尾部在这里收口。** M 的最后一块只有 104 行：写回从 `m_block_idx * 128` 起，TMA 只写到 `shape_m = 2536` 为止，多出来的 24 行被裁掉。N 的最后一块只有 16 列：同理，从 `n_block_idx * 120 = 34 × 120 = 4080` 起，只写 16 列。**第三节说过 load 时越界补零、这里 store 时越界裁剪，两头对上，结果才不错。**

**为什么是 reduce-add 而不是普通 store**：回到第一节的契约——`d` 里已经放着 `c`（host 端 `d.copy_(c)`），这块要加上去。用 reduce-add 省掉"读 d → 加 → 写 d"的一趟往返，加法在 TMA 引擎里做。

## 十二、这份 kernel 为什么只有 362 行

数一下真正做计算的代码：4 条 `wgmma`。

本例整条流水线跑下来：**700 个 tile × 56 次 K 迭代 = 39,200 次迭代**，每次两个 warp-group 各发 4 条指令。按理论算，`2 × 2536 × 4096 × 7168 ≈ 148.9 GFLOP`，H100/H800 级 FP8 峰值约 2 PFLOPS，下限在 75 μs 量级——真实多出来的部分，全花在下面这三件事上：

- 搬运要绕开 CPU：TMA descriptor、multicast、swizzle
- 同步要精确到 warp-group：full / empty、phase、named barrier
- 边界要处理：group 切换、multicast 退化、peer CTA 生死、M/N 尾巴

**写 kernel 的时间，大部分花在"让计算单元不闲着"，不是花在计算上。**

## 下一步

Day 03 接着算 Tiling：`BLOCK_N` 为什么在 24–152 里绕开 2 的幂、算术强度怎么随 block 尺寸变、stages 和块大小怎么互相挤。已有的 [CTA Tiling](../../05-kernel-engineering/deepgemm/cta-tiling.md) 从 FLOP/B 起手，正好接上。

想把这份 kernel 再按源码行号走一遍，看 [逐行详解版](Day02-sm90_fp8_gemm_1d1d_detailed.md)：同一个 shape，从第 1 行按物理顺序讲到第 438 行，27 段。

[返回 DeepGEMM 专题](README.md) · [Day 01：调用链](Day01-调用链.md)

## 附录 A：逐段对照

| 位置 | 内容 | 容易看漏的点 |
| --- | --- | --- |
| 50–60 | 五条 static assert | `BLOCK_K == 128` 由 scale 粒度决定，不是性能调参 |
| 68–78 | smem 尺寸常量 | `ALIGNED_SMEM_SFB_SIZE_PER_STAGE` 单独对齐 128B |
| 96 / 102 | arena 起点与 D | `__align__(1024)` 服务 swizzle-128B |
| 127–147 | 载入 tensor map、初始化 barrier、同步 | full 靠字节、empty 靠人头；初始化后必须 fence |
| 150–157 | 展开预算 + PDL | 展开换 ILP，TMA 组寄存器 40 → 24 |
| 164 | `get_pipeline` | stage 与 phase 必须成对使用；`iter_idx` 跨 tile 不重置 |
| 177 | TMA 领块循环 | 整段只有 1 个线程在执行 |
| 182 | multicast 合法性 | 边界块退化为单播 |
| 196 | grouped 热替换 | commit / wait 防在飞 TMA 用旧描述符 |
| 221–235 | 一个 stage 的生产 | 4 条 TMA 共用一个 barrier，字节一次加总 |
| 257 / 267 | math 领块 + 累加器声明 | 每线程 `BLOCK_N / 2` 个 float |
| 270 | 归还 empty 的 lambda | multicast 下按 lane 指定目标 CTA |
| 282–294 | 等 full + 读 scale | 必须在 `warpgroup_arrive` 之前 |
| 296–311 | WGMMA 发射 + wait | 第 4 个参数兼作 `scale_d` |
| 316–325 | 2×2 提升 | 累加到 `final_accum`，不改 `accum` |
| 328–355 | epilogue | 两道 named barrier + reduce-add |

## 附录 B：本例（2536 × 4096 × 7168）的数字账本

| 代码里的量 | 本例的值 | 从哪来 |
| --- | --- | --- |
| `BLOCK_M / N / K` | 128 / 120 / 128 | heuristics 候选枚举 |
| `kNumStages` | 5 | `(232448 − 61696) / 32768` |
| 共享内存 | 225,536 B（220.25 KiB） | 上限 232,448 B，余 6.75 KiB |
| 输出 tile | 700 | `20 × 35` |
| SM 领块 | 40 个领 6 块、92 个领 5 块 | `700 = 132 × 5 + 40` |
| `num_k_blocks` | 56 | `7168 / 128` |
| 全 kernel K 迭代 | 39,200 | `700 × 56` |
| 每线程累加器 | 60（2 行 × 30 列） | `64 × 120 / 128` |
| 每 stage 搬运 | 32,768 B | `A + B + SFA + SFB` |
| `empty_barriers` 期望 | 8 | `multicast 1 × 256 / 32` |
| 每 tile WGMMA | 448（两个 warp-group） | `2 × 56 × 4` |
| 每线程每 tile 乘加 | 3,360 | `56 × 60` |
| M / N 尾巴 | M 尾块 104 行有效（padding 24）；N 尾块 16 列有效（padding 104） | `2536 − 19×128`、`4096 − 34×120` |
