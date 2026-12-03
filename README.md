# 根据 LLOscope 调优 FlexAttention fwd

在 Typora 打开本页，在浏览器打开链接指向的 HTML。报告随仓库一起保存，查看时不需要安装 LLOscope。

**新增实验：** 在 `reports/` 下为每轮实验建一个目录，存放 Scan、Diff 和对应的结果 JSON；配置放入 `configs/`。在本页记录改动、对照和真机结果，用相对链接指向报告。笔记和产物一起提交；重测另存一版，不覆盖旧结论引用的报告。完整 dump 不入库，只摘录笔记实际引用的证据。

这里的 **FlexAttention** 可以理解为支持多段序列打包的 FlashAttention：多个 segment 拼在同一行里，注意力仍各算各的，不跨段。

## Baseline 前向算法

Dense 和 packed 共用 `QKᵀ → online softmax → PV`，不生成完整的 8K × 8K 注意力矩阵。区别在于调度怎么选 KV，以及哪些位置要做掩码。

1. **先排调度。** 每个 Q 块有 512 个 token。Dense 按 causal 边界保留当前 Q 块能看到的 KV 窗口；contiguous packed 再用 segment 边界缩小范围。调度用 CSR 行偏移把各 Q 块要访问的 KV 窗口排成一张工作列表，并标出每个 Q 块的起止位置。
2. **再按子块计算。** 一个 KV 窗口搬 2,048 个 token，分成两个 1,024-token 计算子块。`Full` 直接算，不加逐元素掩码；`Partial` 做整块矩阵乘，在 softmax 前屏蔽无效分数；`Empty` 跳过计算。
3. **边扫边更新，最后归一化。** 每个非空子块先算缩放后的 `QKᵀ`，再算指数权重 `P` 和 `PV`。每个 Q token 跨子块保留三项 FP32 状态：行最大值 `m`、指数权重和 `l`、待归一化输出 `acc`。新块抬高 `m` 时，先按新基准缩放旧 `l` 和 `acc`，再加上本块贡献。该 Q 块扫完后输出 `acc / l`。

## 调优思路

1. 先在单条 8K causal sequence（dense）上找优化点。
2. Dense 和 contiguous packed 共用 `QKᵀ → online softmax → PV`。Packed 的 segment 边界会改变 KV 访问和掩码，所以 dense 找到的改动要在 packed 单独验证。
3. 每轮只改一项，记录「问题 → 改动 → LLOscope 对照 → 真机结果」。**Dense 对 dense，packed 对 packed**；每组使用相同输入，packed 固定 segment 边界。

## 1. Baseline

### 前向真机配置

| 项目 | #489 的前向基线 |
| --- | --- |
| 硬件与环境 | TPU v6e-1，JAX / JAXLIB `0.8.1` |
| 输入 | BF16，causal；`S=8192, H=96, D=128, B=1/2/4`，seed `0` |
| Tiling | `block_b=1`；`block_q / block_k_major / block_k = 512 / 2048 / 1024` |
| Packed 输入 | 每个 batch row 使用同一组 16 段：`257, 383, 509, 641, 769, 421, 557, 559, 263, 389, 521, 647, 773, 431, 563, 509` |
| 计时 | 先构建 schedule；预热 3 次，采样 10 次。每次等设备完成，取 10 次均值。 |

### PR #480 的历史真机结果

前向 MFU 和延迟来自 [CSR schedule 复测表](https://github.com/IS-Model-Framework/PallasKernels/blob/2151855eaf7d5eca3760ae2e18b9e71912b94965/docs/kernels/flash_attention_performance.md#csr-schedule-更新复测)，其中前向 MFU 与 [Issue #489](https://github.com/IS-Model-Framework/PallasKernels/issues/489) 一致。反向数据引用 #489。

| 方向 | 工况 | Useful MFU（B=1 / 2 / 4） | Issued MFU（B=1 / 2 / 4） | 平均延迟（B=1 / 2 / 4） |
| --- | --- | ---: | ---: | ---: |
| 前向 | Dense（无 segment IDs） | 12.67% / 12.75% / 12.82% | 14.25% / 14.35% / 14.42% | 14.179 / 28.179 / 56.078 ms |
| 前向 | Single-sequence（原 runner：`single_segment=True`） | 12.66% / 12.76% / 12.81% | 14.25% / 14.35% / 14.41% | 14.188 / 28.172 / 56.093 ms |
| 前向 | Packed | 2.02% / 2.06% / 2.08% | 11.19% / 11.39% / 11.48% | 6.021 / 11.833 / 23.470 ms |
| 反向 | single / dense | 未列出 | 约 29% | 24.618 / 48.9 / 97.5 ms |
| 反向 | packed | 未列出 | 21.60%–21.95% | 10.916 / 21.651 / 42.973 ms |

### 本轮真机复测

SkyPilot **#163**（`shared-v6e`）于 2026-12-03 提交。历史 baseline 用 `2151855` 的原 runner，在同一任务内再测第 3、4 节。TPU 尚未分配，以下各列按 `B=1 / 2 / 4` 填写。

| 工况 | 实测均值 ms | 相对历史差异 | Useful MFU | Issued MFU |
| --- | --- | --- | --- | --- |
| Dense | 待测 | 待测 | 待测 | 待测 |
| Single-sequence | 待测 | 待测 | 待测 | 待测 |
| Packed | 待测 | 待测 | 待测 | 待测 |

### 怎么读前向 MFU

两种 MFU 都用 `FLOPs ÷ 实测时间 ÷ BF16 峰值`，峰值沿用原表的 `918 TFLOP/s`。区别在于 FLOPs 怎么数：

- **Useful MFU**：只数满足 causal 和 segment 约束的有效 Q–K 对对应的 QK/PV FLOPs。
- **Issued MFU**：按所有非 `Empty` 子块的整块 QK/PV FLOPs 计数，包含 `Partial` 里会被掩掉的位置。

这两项指向不同的优化问题：

- **Packed 的 Useful 约为 Issued 的 18%**：已发出的矩阵乘中，约 18% 的 FLOPs 对应有效 token 对。可以先看 `Partial` 有多少计算最后被掩掉。
- **Dense 的 Issued 也只有约 14%**：即使没有跨段掩码，共用计算体仍值得检查，重点看 softmax、重排和数据搬运。

## 2. 用 LLOscope 对 baseline 做一次体检

用 #489 的原源码 `2151855`、`B=1, H=96, S=8192, D=128` 和 `512 / 2048 / 1024` 离线编译三种工况：[Dense](reports/baseline/dense/scan.html)、[Single-sequence](reports/baseline/single-sequence/scan.html)、[Packed](reports/baseline/packed/scan.html)。报告由 LLOscope `0d8d69b` 生成。选中 `flex_attention_fwd.1`，在 **Overview** 底部的 **Compilation context & warnings** 核对编译器和输入。

### 报告读数

历史 Dense 主核有 **11,571 个静态 bundles**；Resource Tracks 记录 **33,325 个 VALU 槽**、**7,144 个 VMEM spill 写槽**和 **7,930 个 fill 读槽**。第 3 节的 Dense 原布局用当前源码，有 **11,602 个 bundles**，作为候选的同版本对照。

### 问答 1：为什么 VALU 这么多？

**答：** 数据搬动是明显的排查方向。[主核 LLO](reports/baseline/dense/evidence/flex_attention_fwd.final_bundles.txt) 里有 **7,280 条 `vrot.slane`** 和 **4,376 条 `vcombine.low/high`**。它们是 opcode 次数，不能与 VALU 槽数直接相加或相除。

### 问答 2：为什么有这么多重排？是 BF16 输入解包吗？

**答：** 首先看 softmax 行状态。原实现把每行的 `m/l` 紧凑保存，读写时需要在分数块布局和行状态布局间转换；BF16 的 Q/K 不因这条路径先解包成 FP32。第 3 节只改变 `m/l` 的布局，保留内部概率 `P` 的 BF16 转换，检查这些重排是否随之减少。

## 3. 尝试一：减少重排 opcodes

**原来的做法：** 每个 Q token 的 `m/l` 紧凑保存在 `[Q]`。计算时把行状态广播回分数块，写回时再收拢。

**改动：** [行布局配置](configs/flex_attention_8k_row_lanes.yaml) 开启 `row_state_lanes`，让 `m/l` 按 `[Q,128]` 保存，试用更多 scratch 换更少重排。保持 `512 / 2048 / 1024`、掩码和概率转换不变。

| 工况 | 原版 Scan | 改动后 Scan | Diff |
| --- | --- | --- | --- |
| Dense | [原布局](reports/idea-1/dense/control/scan.html) | [行布局](reports/idea-1/dense/row-lanes/scan.html) | [Dense Diff](reports/idea-1/dense/diff.html) |
| Packed（历史 16 段） | [原布局](reports/idea-1/packed/control/scan.html) | [行布局](reports/idea-1/packed/row-lanes/scan.html) | [Packed Diff](reports/idea-1/packed/diff.html) |

**Dense 读数：** `flex_attention_fwd.1` 匹配成功。静态 bundles **11,602 → 8,336**，VALU 槽 **33,325 → 22,314**，VMEM spill/fill 槽合计 **15,074 → 10,910**，scoped VMEM **+164 KiB**。主核 `vrot.slane` **7,280 → 0**，`vcombine.low/high` **4,376 → 0**；这支持继续验证行状态布局，但还没有真机收益数据。

**Packed 读数：** 原版和候选共用历史 16 段生成的 [schedule](reports/idea-1/packed/schedule.npz)，主核匹配成功。静态 bundles **12,385 → 9,023**，VALU 槽 **36,447 → 25,224**，VMEM spill/fill 槽合计 **17,680 → 13,300**，scoped VMEM **+156 KiB**。主核 `vrot.slane` **7,280 → 0**，`vcombine.low/high` **4,376 → 0**。

### 本轮真机实测（#163，待分配 TPU）

沿用第 1 节的 96-head 输入和 `512 / 2048 / 1024`。在同一台 TPU 上重跑原布局与 `row_state_lanes`，只改行状态布局。各列按 `B=1 / 2 / 4` 填写。

| 工况 | 数值正确性 | 延迟 ms（原版 → 改动后） | Useful MFU（原版 → 改动后） | Issued MFU（原版 → 改动后） |
| --- | --- | --- | --- | --- |
| Dense | 未测 | 未测 | 未测 | 未测 |
| Packed（历史 16 段） | 未测 | 未测 | 未测 | 未测 |

## 4. 尝试二：增大 KV 计算子块

**原来的做法：** 这组独立实验固定 `Q256 / KV-major512`；[K128 对照配置](configs/flex_attention_8k_k128.yaml) 把一个 KV 窗口分成四个计算子块，每个非空子块更新一次 `m/l/acc`。

**改动：** [K256 候选配置](configs/flex_attention_8k_k256.yaml) 只将 `block_k` 改为 `256`，满窗由四次状态更新变为两次。两边都是 96 heads，且均使用原行布局。

| 工况 | 原版 Scan | 改动后 Scan | Diff |
| --- | --- | --- | --- |
| Dense | [K128](reports/idea-2/dense/k128/scan.html) | [K256](reports/idea-2/dense/k256/scan.html) | [K128 → K256 Diff](reports/idea-2/dense/diff.html) |

**Dense 读数：** 主核匹配成功。静态 bundles **7,265 → 4,354**，VALU 槽 **15,703 → 9,217**，循环内 VMEM spill/fill 槽合计 **1,448 → 1,198**，scoped VMEM **+144 KiB**。这是不同 compute tile 的静态指令体差异，不是 #489 基线的加速比。

### 本轮真机实测（#163，待分配 TPU）

沿用第 1 节的 dense 输入和计时方法。对照 tile 为 `256 / 512 / 128`，候选为 `256 / 512 / 256`。这组只验证计算子块大小的影响，不拿 `128 → 256` 的结果和历史 `512 / 2048 / 1024` 算加速比。各列按 `B=1 / 2 / 4` 填写。

| 工况 | 数值正确性 | 延迟 ms（K128 → K256） | Useful MFU（K128 → K256） | Issued MFU（K128 → K256） |
| --- | --- | --- | --- | --- |
| Dense | 未测 | 未测 | 未测 | 未测 |

**实测问题：** 少做状态更新能否抵过更大的计算子块？
