# 根据 LLOscope 调优 FlexAttention fwd

本仓库是调优笔记的唯一维护版本；Typora 笔记目录里的旧副本不再同步。可以用 Typora 打开仓库里的本页，在浏览器打开随仓库保存的 HTML；查看报告不需要安装 LLOscope。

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

SkyPilot **#163** 于 2026-12-03 在 TPU v6e-1 上完成，JAX/JAXLIB `0.8.1`，libtpu `0.0.30`。历史 baseline 使用 `2151855` 的原 runner；每组预热 3 次，取 10 次同步采样的均值。各列按 `B=1 / 2 / 4` 排列。见 [原始采样](results/job-163/baseline/baseline.json)、[运行环境](results/job-163/environment.txt) 和 [源码版本及哈希](results/job-163/provenance.txt)。

| 工况 | 实测均值 ms | 相对历史差异 | Useful MFU | Issued MFU |
| --- | --- | --- | --- | --- |
| Dense | 14.387 / 28.585 / 56.974 | +1.47% / +1.44% / +1.60% | 12.49% / 12.57% / 12.61% | 14.05% / 14.14% / 14.19% |
| Single-sequence | 14.397 / 28.585 / 56.944 | +1.47% / +1.46% / +1.52% | 12.48% / 12.57% / 12.62% | 14.04% / 14.14% / 14.20% |
| Packed | 6.055 / 11.905 / 23.609 | +0.57% / +0.61% / +0.59% | 2.01% / 2.05% / 2.06% | 11.13% / 11.32% / 11.41% |

三种工况共 9 组，复测比历史均值慢 **0.57%～1.60%**。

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

**Dense 读数：** `flex_attention_fwd.1` 匹配成功。静态 bundles **11,602 → 8,336**，VALU 槽 **33,325 → 22,314**，VMEM spill/fill 槽合计 **15,074 → 10,910**，scoped VMEM **+164 KiB**。主核 `vrot.slane` **7,280 → 0**，`vcombine.low/high` **4,376 → 0**。

**Packed 读数：** 原版和候选共用历史 16 段生成的 [schedule](reports/idea-1/packed/schedule.npz)，主核匹配成功。静态 bundles **12,385 → 9,023**，VALU 槽 **36,447 → 25,224**，VMEM spill/fill 槽合计 **17,680 → 13,300**，scoped VMEM **+156 KiB**。主核 `vrot.slane` **7,280 → 0**，`vcombine.low/high` **4,376 → 0**。

### 本轮真机实测（#163）

沿用第 1 节的 96-head 输入和 `512 / 2048 / 1024`。在同一台 TPU 上重跑原布局与 `row_state_lanes`，只改行状态布局。各列按 `B=1 / 2 / 4` 填写。

| 工况 | 数值正确性 | 延迟 ms（原版 → 改动后） | Useful MFU（原版 → 改动后） | Issued MFU（原版 → 改动后） |
| --- | --- | --- | --- | --- |
| Dense | 通过；最大绝对误差 0 | 14.391 / 28.563 / 56.930 → 9.416 / 18.657 / 37.110 | 12.49% / 12.58% / 12.62% → 19.08% / 19.26% / 19.37% | 14.04% / 14.15% / 14.20% → 21.47% / 21.67% / 21.79% |
| Packed（历史 16 段） | 通过；最大绝对误差 0 | 6.025 / 11.875 / 23.569 → 4.360 / 8.559 / 16.957 | 2.02% / 2.05% / 2.07% → 2.80% / 2.85% / 2.87% | 11.18% / 11.35% / 11.43% → 15.45% / 15.74% / 15.89% |

**结论：** Dense 三个 batch 均约 **1.53×**，Packed 为 **1.38～1.39×**。同工况的 Issued FLOPs 不变，收益体现在延迟下降。Packed 的有效 FLOPs 仍约占 Issued FLOPs 的 18%。见 [Dense B=1 采样](results/job-163/experiments/row-layout-dense-b1.json) 和 [Packed B=1 采样](results/job-163/experiments/row-layout-packed-b1.json)。

## 4. 下一轮：查 Packed 的无效计算

1. **把尝试一作为后续实验对照。** 固定 `row_state_lanes=true` 和 `512 / 2048 / 1024`。历史 #489 结果继续保留作参照；在扩大 shape、segment 分布和数值回归覆盖前，先不把行布局设为默认。
2. **先查现有 schedule，不改 tile。** 历史 16 段 Packed 在 `B=1` 有 **24 个 Partial、0 个 Full**；尝试一前后数量相同，Useful/Issued 仍是 **18.09%**。按 Q 块和 KV 子块列出有效 Q–K 对数量，标出最浪费的块，再用 LLOscope 对照对应的 Partial 路径。目标是找到能少发整块计算、又不丢有效 token 对的改动。
3. **找到候选后只改一项。** Packed 用原 16 段输入，Dense 做同机回归；跟踪延迟、输出误差、Issued FLOPs 和 schedule 构建开销。只有当证据指向 KV 计算粒度时，再以尝试一为对照，固定 Q tile、KV DMA 窗口与行布局，只改变 `block_k`，单独验证 Dense 和 Packed。

## 5. 尝试三至九：共同配置与对照关系

| 项目 | 本组已有实验 |
| --- | --- |
| 硬件 | 一张共享 TPU v6e-1 |
| 环境 | JAX / JAXLIB `0.12.1`，libtpu `0.0.53.2` |
| 原始对照源码 | PR #480 合并提交 `5fc3de2ef9ec07fe0b76483964011fde8277d28d` |
| 输入 | Q/K/V 为 BF16 `[B,96,8192,128]`，dense causal forward，无 segment / bias；seed=0，normal × BF16(0.02) |
| 缩放与输出 | `sm_scale=1/sqrt(128)`；下面的主性能比较只输出 O |
| 原版 tiling | Q512 / KV-major2048 / inner K1024 |
| 综合候选 | Q512 拆成 Q256+Q256；完整 KV8192 驻留；inner K1024；grid `(B,96,16)` |
| 计算量 | B1 useful matmul FLOPs：1,649,468,768,256；issued matmul FLOPs：1,855,425,871,872；B2/B4 线性放大 |
| MFU | 对应口径的 matmul FLOPs ÷ 对应耗时 ÷ 918 TFLOP/s；不代表实测 MXU busy 比例 |

第 1 节的 #163 使用 JAX `0.8.1` / libtpu `0.0.30`，源码和统计口径也不同。本组各项均使用各自同轮对照；不将其耗时直接接在 #163 后面计算累计收益。以下真机耗时使用已有记录的**中位数**，区别于第 1 节的均值；host 同步耗时和完整 kernel device 耗时分别列出。

| 候选 | 实际对照 | 已有真机证据 |
| --- | --- | --- |
| Full-major 局部状态 | 原 PR480 同 tiling | job79，B1 |
| 完整 KV 驻留 | 原 PR480，仅 `block_k_major: 2048→8192` | job88，B1 |
| Q-parallel | 原 PR480；同时改变 KV 窗口和状态组织 | job79，B1，组合消融 |
| 两组 Q 子块 | 不拆 Q 的 Q-parallel；二者均为完整 KV 驻留和局部循环状态 | job79，B1；四项组合另有 job102 B1/2/4 |
| scale 先乘 | 原四项综合候选，仅三行 base-2 改写 | 静态 A/B 及 job171 四轮 B1 真机对照完成；device 耗时降低 2.10% |
| 首轮特异化 | 完整转置数据流版，即下文 PV 转置 plus | 静态 A/B、CPU 解释执行及 job173 三轮 B1 真机对照完成；device 耗时降低 1.22% |
| PV 转置 plus | 原四项综合候选 | 静态 A/B、CPU 解释执行及 job170 三轮 B1 真机对照完成；device 耗时降低 1.82% |

最后三项不是依次叠加的实验链：scale 先乘和 PV 转置 plus 分别从原综合候选出发；首轮特异化叠加在 PV 转置 plus 上。本次只整理本地已有结果，作业状态来自落盘快照，不代表实时队列。

## 6. 尝试三：在 Full-major 内保留在线 softmax 状态

**原来的做法：** 原版每个非 Empty 的 K1024 子块分别从 VMEM scratch 读取并写回 `m/l/acc`。一个全 Full 的 KV-major2048 含两个子块，中间存在可检查的状态持久化路径。

**改动：** [Full-major 实现参考](reports/idea-3/dense/source/flex_full_major.py) 在一个 major 的所有子块均为 Full 时，用局部变量连续计算两个 K1024，major 结束后再保存状态；mixed major 回退原实现。保留原 worklist、Q512、KV-major2048、inner K1024 和矩阵工作量。

| 工况 | 原版证据 | 改动后证据 | 对照说明 |
| --- | --- | --- | --- |
| Dense B1 | [baseline 原始采样](results/job-79/bench_flex_dense_b1_4dd9b94a71.json) | [Full-major 原始采样](results/job-79/bench_full_major_dense_b1_32bb70128e.json) | 同轮 job79；[状态访问模型](reports/idea-3/dense/state-model.json) |

**编译与数据流读数：** 源码模型下，每 head 状态读写轮数由 72 降至 48，B1 减少约 1.143 GiB 的逻辑 VMEM load+store。该值不是 HBM DMA 节省，也不是实测动态 spill 流量。baseline 已有 DMA 双缓冲、软件流水及 MXU/vector 共发射；该候选不以“原版没有流水”为前提。当前未找到该项独立整理的 Scan/Diff HTML，因此保留原始采样与状态访问模型入口。

### 已有真机实测（job79，B1）

| 配置 | 正确性 | host 中位 ms（原版 → 改后） | Useful MFU（原版 → 改后） | Issued MFU（原版 → 改后） |
| --- | --- | --- | --- | --- |
| Q512 / major2048 / K1024 | 小规模完整参考及生产抽样参考通过 | 10.7282 → 10.2134 | 16.7485% → 17.5926% | 18.8398% → 19.7892% |
| 负对照：major1024 / K1024 | 通过 | 11.2713 → 11.3059 | 15.9414% → 15.8926% | 17.9319% → 17.8770% |

同轮完整 kernel device 中位数为 **10.4876 → 9.9793 ms**，每版 5 次事件，见 [job81 后续解析](results/job-81/device_timing_compact.json)。

**结论：** major 内有两个子块时，host 耗时约降低 **4.80%**；只有一个子块的负对照未见收益。该结果支持局部状态复用方向；它只覆盖 Full-major 快路径，不能等同于综合候选“整条 KV 循环都用 carry”的独立消融。B2/B4 和 packed 独立性能未在该记录中验证。

## 7. 尝试四：把完整 8192 K/V 窗口驻留在 VMEM

**原来的做法：** KV-major 为 2048，沿 Q worklist 移动时会重新访问此前的 K/V 区间。窗口变化检测虽能复用相邻相同窗口，仍有重复 HBM 读取。

**改动：** job88 保持 kernel Python 不变，只将 `block_k_major` 从 2048 改为 8192 并重建 schedule；Q512、inner K1024 不变。扩大窗口也会改变 worklist 长度和 major 内展开结构，不能解释成纯带宽微基准。

| 工况 | 原版 | 改动后 | 对照证据 |
| --- | --- | --- | --- |
| Dense B1 | KV-major2048 | KV-major8192 | [job88 原始汇总与检查](results/job-88/summary.json)、[配置](configs/idea-4-dense.json) |

**搬运读数：** 主张量读取模型为 **3648 → 576 MiB/次调用**；5 次捕获窗口的 HBM→VMEM 请求字节与该模型仅差少量元数据残差。5 次捕获的 strided DMA 指令数 **49,920 → 16,320**。这是整个捕获窗口的硬件计数，不是逐调用独立计数，也不是全部 HBM 总线事务量。

### 已有真机实测（job88，B1）

| 计时边界 | 中位 ms（原版 → 改后） | Useful MFU（原版 → 改后） | Issued MFU（原版 → 改后） | 耗时降低 |
| --- | --- | --- | --- | --- |
| host 同步 | 10.474060 → 10.125965 | 17.1548% → 17.7446% | 19.2968% → 19.9602% | 3.3234% |
| 完整 kernel device | 10.249915 → 9.907740 | 17.5300% → 18.1354% | 19.7188% → 20.3998% | 3.3383% |

生产配置对 17 个 Q 行、全部 head 做独立参考检查并检查完整输出 finite；两版最大绝对误差均为 `1.6580336e-5`。另以 H2/S8192、输入幅值 1 检查全部 8192 行，最大绝对误差 `0.00725293`，通过 `atol=rtol=0.01`。

**结论：** 单参数扩大 KV 窗口已有同轮实测支持，B1 device 耗时降低约 **3.34%**。该收益不能与其他轮次的收益直接相加。B2/B4 未测；本项没有独立 Scan/Diff HTML 对照。

## 8. 尝试五：将 Q 块改为独立 parallel program

**原来的做法：** baseline 沿 worklist 处理多个 Q/KV-major，head 轴 parallel，worklist 轴按原依赖顺序执行；Q 行状态需要跨 major 保持。

**改动：** [Q-parallel 实现](reports/idea-5/dense/source/dense_q_parallel_probe.py) 使用 `(B,H,S/Q)` grid，三个轴均标记 parallel；每个 Q512 program 内遍历自己的 causal KV 前缀，用 `lax.fori_loop` 传递 FP32 `m/l/acc`，循环结束后归一化并写输出。K/V 的 BlockSpec 为整个 8192 窗口。

| 工况 | 原版证据 | 改动后证据 | 对照说明 |
| --- | --- | --- | --- |
| Dense B1 | [baseline](results/job-79/bench_flex_dense_b1_4dd9b94a71.json) | [Q-parallel](results/job-79/bench_q_parallel_dense_b1_ae2bb0f72d.json) | 同轮 job79；KV 窗口、grid 和状态组织一起改变 |

**编译与数据流读数：** QK 仍为 `[512,128]@[128,1024]`，PV 仍为 `[512,1024]@[1024,128]`；每 head 72 对 QK/PV，issued FLOPs 不变。完整 KV 窗口由 BlockSpec 确认；原 harness 的 `Kmajor=2048` 标签不是该实现的实际 DMA 窗口。未找到只改变 Q-parallel 标记、其余实现完全不变的独立性能对照，也未找到该项单独整理的 Scan/Diff HTML。

### 已有真机实测（job79，B1）

| 工况 | 正确性 | host 中位 ms（原版 → 改后） | Useful MFU（原版 → 改后） | Issued MFU（原版 → 改后） |
| --- | --- | --- | --- | --- |
| Dense B1 | 小规模完整参考及生产抽样参考通过 | 10.7282 → 10.0194 | 16.7485% → 17.9333% | 18.8398% → 20.1725% |

同轮完整 kernel device 中位数为 **10.4876 → 9.7916 ms**，见 [设备事件解析](results/job-81/device_timing_compact.json)。

**结论：** 这组调度、驻留和循环状态组合的 host 耗时约降低 **6.61%**。已有数据不能给出“单独 Q-parallel”的收益，不能用 job79 Q-parallel 减去 job88 KV 驻留推算它。该项只有 B1 生产性能。

## 9. 尝试六：Q512 拆成两个 Q256，调整 QK/softmax/PV 顺序

**原来的做法：** Q-parallel 版每次处理一个 Q512，顺序为该块的 QK、softmax、PV，使用一组在线状态。

**改动：** [双 Q 子块实现](reports/idea-6/dense/source/rpa_q_subchunks_probe.py) 将 Q512 拆成两个独立 Q256，各有 `m/l/acc`，顺序为 `QK+softmax(0) → QK+softmax(1) → PV(0) → PV(1)`。两组共用父 Q512 的 rounded causal KV 前缀，保留完整 KV8192 驻留、Q-parallel 和末尾归一化输出。

| 运算 | 不拆 Q | 双 Q 子块 |
| --- | --- | --- |
| QK | `[512,128]@[128,1024]` | 两次 `[256,128]@[128,1024]` |
| PV | `[512,1024]@[1024,128]` | 两次 `[256,1024]@[1024,128]` |
| 每 head QK/PV 对数 | 72 | 144，每对 M 减半 |

**编译读数：** [job102 真实 Mosaic](reports/idea-6/dense/candidate/mosaic.mlir) 确认两组 Q256、K/V 各 `8192×128` BF16、六个 FP32 SSA loop carry、三个 parallel grid 轴及 `scratch_operands=0`。[匹配 FINAL LLO 的 spill 摘录](reports/idea-6/dense/candidate/evidence/spill-excerpt.txt) 仍存在 spill。源码排序和 loop carry 不能证明动态计算重叠或全部寄存器驻留。

### 已有 Q 拆分对照（job79，B1）

| 对照 → 候选 | host 中位 ms | Useful MFU | Issued MFU |
| --- | --- | --- | --- |
| Q-parallel、不拆 Q → 双 Q 子块 | 10.0194 → 9.2656 | 17.9333% → 19.3923% | 20.1725% → 21.8137% |

同轮完整 kernel device 中位数 **9.7916 → 9.0415 ms**。见 [Q-parallel 采样](results/job-79/bench_q_parallel_dense_b1_ae2bb0f72d.json)、[双 Q 采样](results/job-79/bench_rpa_subchunks_dense_b1_c8ae646532.json) 和 [device 解析](results/job-81/device_timing_compact.json)。两者均通过小规模完整参考及生产抽样参考。

**结论：** 在完整 KV 驻留、Q-parallel 和局部状态的基础上，Q 拆分与计算顺序调整这一组改动使 host 耗时约降低 **7.52%**。它同时改变 matmul M 和调用次数，无法把收益全部归为计算重叠。

### 四项综合候选复测（job102，B1/2/4）

四项指：完整 KV 驻留、Q-parallel、在线状态通过循环 carry 传递并在最后输出、Q 拆分与顺序调整。此处比较原 PR480 与已有四项组合，未把各项历史百分比相加。

| B | 正确性 | host 中位 ms（原版 → 综合候选） | Useful MFU（原版 → 综合候选） | Issued MFU（原版 → 综合候选） | host 耗时降低 |
| --- | --- | --- | --- | --- | --- |
| 1 | 生产抽样参考通过 | 10.489255 → 9.204140 | 17.1300% → 19.5217% | 19.2689% → 21.9593% | 12.2517% |
| 2 | 生产抽样参考通过 | 20.783769 → 18.211620 | 17.2905% → 19.7325% | 19.4494% → 22.1964% | 12.3758% |
| 4 | 生产抽样参考通过 | 41.320484 → 36.156579 | 17.3939% → 19.8781% | 19.5657% → 22.3601% | 12.4972% |

B1 完整 kernel device 中位数 **10.251204 → 8.981201 ms**，Useful MFU **17.5278% → 20.0063%**，Issued MFU **19.7163% → 22.5044%**，device 耗时降低 **12.3888%**。B2/B4 没有同轮 device 计时。

每实现每 batch 独立进程，预热 3 次、10 次 host 同步采样；B1 另采每版 5 次完整 custom-call 的 `device_duration_ps`。小规模 `[1,2,2048,128]` 幅值 1 做完整 2048 行参考；生产规模仅检查 17 个 Q 行、全部 B/H，并检查全部输出 finite/shape/dtype。生产最大绝对误差均约 `1.6580336e-5`，cosine 均大于 0.99999998。

| 工况 | 原版编译产物 | 综合候选编译产物 | 实测与说明 |
| --- | --- | --- | --- |
| Dense B1 | [Mosaic](reports/idea-6/dense/control/mosaic.mlir) | [Mosaic](reports/idea-6/dense/candidate/mosaic.mlir) | [原始 comparison.json](results/job-102/comparison.json) |
| 综合候选后续静态检查 | — | [LLOscope HTML](reports/idea-6/dense/candidate/scan.html) | [静态计数审计](reports/idea-6/dense/metrics_audit.json)，非 job102 新真机计时 |

**组合结论：** 四项组合相对该轮原版，B1/2/4 host 耗时降低约 **12.3%～12.5%**；B1 device 约 **1.1414×**。它是 dense 专用实验候选，不能直接外推 packed。详情见 [四项组合原始对比](results/job-102/comparison.json)。

## 10. 尝试七：scale 先乘，合并 exp 的换底系数

**原来的做法：** 先以 `sm_scale` 缩放 score，再对 `score-m` 与 `m_old-m_new` 调用自然指数 `exp`；底层以 `exp2` 实现，产生显式 `×log2(e)` 换底乘法。

**改动：** 以原综合候选为对照，只改三行，将 `log2(e)` 合入 score 的缩放系数，并把两处 `exp` 改为 `exp2`。本项不是在 BF16 Q 上预乘 scale。

```diff
- scores *= sm_scale
+ scores *= sm_scale * math.log2(math.e)
- probabilities = jnp.exp(scores - m_next[:, None])
- alpha = jnp.exp(m_previous - m_next)
+ probabilities = jnp.exp2(scores - m_next[:, None])
+ alpha = jnp.exp2(m_previous - m_next)
```

| 工况 | 原版 Scan | 改后 Scan | Diff / 读数 |
| --- | --- | --- | --- |
| Dense B1，Q256+256 / K1024 / KV8192 | [原版](reports/idea-7/dense/control/scan.html) | [base-2](reports/idea-7/dense/candidate/scan.html) | [原生 Diff](reports/idea-7/dense/diff.html)、[并排计数](reports/idea-7/dense/summary.json) |

**Dense 读数：** 显式 `×1.442695` 位点 **576 → 0**；`vmul.f32` **1280 → 704**；VALU 槽 **5994 → 5411**；scheduled bundles **2346 → 2242**。`vexp2` 576 和 `vmatmul` 256 均不变；spill/fill 合计 **4679 → 4738**，增加 1.26%。真实缩放常数从 `0.088388346` 变为 `0.12751743`。

### 真机补测（job171，2026-12-03）

补入“核实 LLO timeline 配置 (2)”的最终结果。同一 TPU v6e-1、JAX/JAXLIB `0.12.1`、libtpu `0.0.53.2`，保持本节输入、分块和仅输出 O 的边界；下载后的源码 SHA256 与静态 A/B 一致，kernel 仅第 96、99、100 行变化。

四轮顺序 AB、BA、AB、BA，每次独立子进程，10 次预热、30 次 host 同步采样、10 次 profiler 调用，每版共 120 个 host 样本、40 个设备样本。主比较值为**四次运行各自的 device 中位数再取中位数**，MFU 也使用此值；区别于尝试八、九合并 15 次事件的中位数。设备时间来自完整 custom-call 的 XPlane `device_duration_ps`。

| 指标 | 原综合候选 | 三行 base-2 改写 |
| --- | ---: | ---: |
| device 中位数的中位数 ms（主比较） | 8.981792 | **8.793064** |
| 40 个 device 样本合并中位 ms（补充） | 8.981804 | 8.792344 |
| host 同步中位 ms | 9.201190 | 9.010859 |
| Useful MFU（918 TFLOP/s） | 20.004995% | **20.434366%** |
| Issued MFU（918 TFLOP/s） | 22.502872% | **22.985856%** |
| Useful MFU（XPlane 峰值 946.7 TFLOP/s） | 19.398527% | 19.814882% |
| Issued MFU（XPlane 峰值 946.7 TFLOP/s） | 21.820679% | 22.289021% |

四轮配对的 device 耗时降低分别为 **2.119%、1.979%、2.131%、2.111%**。按主比较值，耗时降低约 **2.10%**、加速比约 **1.02146×**；918 口径 Useful MFU 增加 **0.429372 个百分点**，Issued MFU 增加 **0.482984 个百分点**。946.7 是该次 XPlane 报告的峰值，作为同一测量的另一套分母单独列出。

**真机正确性：** 小规模 `[1,2,2048,128]`、幅值 1 做独立 NumPy FP32 全行参考；生产规模对采样 Q 行、全部 96 个 head 做独立 FP32 参考，并检查全部输出 finite。生产参考最大绝对误差两版均为 **0.00013500452**。此外比较完整生产 O 的 **100,663,296** 个元素：最大绝对差 **7.6293945e-6**，仅 319 个元素不同，cosine 约 0.999999999997，通过 `atol=rtol=0.01`。完整候选间比较与生产抽样独立参考分别记录。

见 [完整实测报告](results/job-171/base2_ab/RESULTS.md)、[原始汇总与四轮样本](results/job-171/base2_ab/summary.json)、[三行源码及 80 个设备样本核验](results/job-171/artifact_verification.json)。此前的[排队状态快照](results/job-171/status-snapshot.json) 保留为历史记录。本次固定 `return_lse=False`；三行改写没有修复可选 LSE 分支的换底单位，不覆盖开启 LSE 的情况。

**结论：** 这份严格三行改写在固定 B1 dense 配置上已有约 **2.10% 的完整 kernel device 耗时收益**。换底乘法减少、spill/fill 静态位点增加与净加速同时存在；不能按静态 bundles 或 VALU 降幅推算真机收益，也不能分离各类指令的独立耗时贡献。静态证据仍见 [汇总 JSON](reports/idea-7/dense/summary.json) 和 [三行差异核对](reports/idea-7/dense/source_diff_verification.json)。

## 11. 尝试八：首轮特异化，直接建立 m/l/acc

**原来的做法：** PV 转置 plus 的 KV 循环从 0 开始，每轮统一执行 `alpha=exp(m_old-m_new)`、`alpha*l_old+sum(P)`、`alpha*acc_old+PV`。首轮旧状态为 `m=-inf,l=0,acc=0`，不必按通用路径合并。

**改动：** 在完整转置数据流上拆出 KV=0，直接令 `m=max(score)`、`l=sum(P)`、`acc=PV`；后续循环从 KV=1 开始。`first` 是 Python tracing 常量，不增加每轮设备条件分支。此项的对照是尝试九的版本，未叠加尝试七的 base-2 改写。

| 工况 | 原版 Scan | 改后 Scan | Diff / 读数 |
| --- | --- | --- | --- |
| Dense B1，完整转置数据流 | [统一循环](reports/idea-8/dense/control/scan.html) | [首轮拆出](reports/idea-8/dense/candidate/scan.html) | [原生 Diff](reports/idea-8/dense/diff.html)、[区域计数](reports/idea-8/dense/region_comparison.json) |

**首轮读数：** 每次 KV 更新包含两组 Q256；`vmul.f32` **1096 → 1024**，`vadd.f32` **780 → 712**，`vexp2` **516 → 512**；首轮两个向量寄存器相乘的 68 条操作消失。矩阵指令仍为 192，逻辑 matmul FLOPs 不变。

B1 有 1536 个 Q program、6912 次 KV 更新，分为 1536 次首轮和 5376 次后续更新。按源码次数加权，并计入末尾归一化，`vmul.f32` 估算 **7,673,856 → 7,563,264（−1.44%）**，`vadd.f32` **5,391,360 → 5,286,912（−1.94%）**。这是清单模型，不是动态采样或周期估算。

**后续循环读数：** 选定后续体的静态 bundles **1805 → 1732**，fill **2176 → 1968**，spill **1452 → 1454**。整 kernel 的静态 bundles 反而 **2134 → 3784**，因为同时保留首轮体和后续体；不能把静态矩阵代码位置翻倍解释为实际矩阵工作量翻倍。spill 分配空间 **3,076,096 → 2,723,840 B**。

### 已有正确性与真机结果

实际两份 Pallas 函数在 CPU `interpret=True`、`[1,2,2048,128]`、输入幅值 0.02 / 1.0 下，完整 O 和 LSE 最大绝对差均为 **0**；覆盖只有首轮和存在后续更新的 Q 块。见 [CPU 检查](reports/idea-8/dense/cpu_correctness.json)。

### 真机补测（job173，2026-12-03）

补入“核实 LLO timeline 配置”的最终结果：同一 TPU v6e、JAX/JAXLIB `0.12.1`、libtpu `0.0.53.2`；生产 BF16 `[1,96,8192,128]`，FP32 累加，Q512 拆两组 Q256、K1024、完整 KV8192、causal、`sm_scale=1/sqrt(128)`，计时只返回 O。两版源码 SHA256 与本节静态 A/B 一致。基线是本轮重新测量的完整转置版，收益按 job173 独立计算。

设备采集三轮依次为 before→after、after→before、before→after，每轮每版预热后采 5 次完整 custom-call，共每版 **15 个设备事件**；主比较取合并样本中位数。host 单独按 ABBA/BAAB 顺序测三轮，每个测量块预热 5 次、同步采样 20 次，每版共 120 个 host 样本。device 时间来自 TPU `XLA Ops` 的正值 `device_duration_ps`，没有开启内部逐指令 tracing。

| 指标 | 完整转置版 | 完整转置 + 首轮特化 |
| --- | ---: | ---: |
| 完整 kernel device 中位 ms | 8.818056 | **8.710185** |
| host 同步中位 ms | 9.022939 | 8.915880 |
| Issued MFU（918 TFLOP/s） | 22.920710% | **23.204571%** |
| Useful MFU（918 TFLOP/s） | 20.376451% | **20.628803%** |
| Issued MFU（XPlane 峰值 946.7 TFLOP/s） | 22.225849% | 22.501105% |
| Useful MFU（XPlane 峰值 946.7 TFLOP/s） | 19.758722% | 20.003424% |

三轮设备耗时分别降低 **1.190%、1.234%、1.205%**。合并样本的 device 耗时降低 **1.223300%**，加速比 **1.012384×**，MFU 相对提高 **1.238450%**。按 918 口径 Issued MFU 增加 **0.283861 个百分点**；三份原始 XPlane 均报告峰值 946.7 TFLOP/s，按此分母增加 **0.275256 个百分点**。两套 MFU 不混用。

**真机正确性：** 生产输入 seed=0、normal(FP32)×0.02 再转 BF16。独立 pure-JAX FP32 HIGHEST 参考按 Q128 分块，覆盖全部 **8192 行、96 个 head**；两版最大绝对误差均为 **0.00013566017**，最低分块 cosine 均为 **0.99998915195**，通过 `atol=rtol=0.01`、cosine>0.9999。两版完整生产 O 比较最大绝对差为 **0**。另在 `[1,1,2048,128]`、幅值 0.02 / 1.0 上验证完整 O、LSE 及两版间一致性；生产 H96 的计时和全量参考只输出 O。

首次 job169 的小规模 H2 可选 LSE 输出被 TPU rank-3 BlockSpec 对齐检查拒绝，未产生性能数据。job173 将该辅助检查改为 H1；生产 H96/O-only 配置及两份冻结 kernel 均未改变。见 [源码清单与重试原因](results/job-173/source_manifest.json)、[完整正确性和采样 manifest](results/job-173/first_kv_ab/manifest.json)、[实测汇总](results/job-173/first_kv_ab/summary.json)、[946.7 峰值口径](results/job-173/profiler_peak_mfu.json)、[profile 哈希和样本核验](results/job-173/verification.json)、[完整实测报告](results/job-173/RESULTS.md)。此前的 [job169 状态快照](results/job-169/status-snapshot.json) 保留为历史记录。

**结论：** 首轮特化在本配置上确认约 **1.22% 的 device 耗时收益和 1.24% 的 MFU 相对提升**。首轮算术减少、后续体调度和 spill/fill 变化共同存在，当前测量不能唯一分摊收益来源。该结果是同一作业三轮重复观察，尚未证明跨作业、其他生产输入尺度或 batch 的普遍收益。静态数据继续保留在 [汇总 JSON](reports/idea-8/dense/summary.json)。

## 12. 尝试九：PV 转置 plus，全程保留转置数据流

**原来的做法：** 原综合候选每个 Q256 的 score / P 为 `[Q,KV]`，acc 为 `[Q,D]`。PV 是 `[256,1024]@[1024,128]`，输出宽度 N=128；布局和矩阵结果取回路径值得检查。

**改动：** [完整转置实现](reports/idea-9/dense/source/rpa_q_subchunks_transposed_flow_probe.py) 同时改变 QK、softmax、PV 和 acc 的方向：先算 KQᵀ，P 保持 `[KV,Q]`；算 VᵀPᵀ，acc 保持 `[D,Q]`；最后一次恢复输出方向。Q 拆分、KV 窗口、causal 前缀和在线更新语义不变。

| 阶段 | 原综合候选 | PV 转置 plus |
| --- | --- | --- |
| QK | `[256,128]@[128,1024] → [256,1024]` | `[1024,128]@[128,256] → [1024,256]` |
| softmax | 沿 `[Q,KV]` 的 KV 轴归约 | 沿 `[KV,Q]` 的 KV 轴归约 |
| PV | `[256,1024]@[1024,128] → [256,128]` | `[128,1024]@[1024,256] → [128,256]` |
| acc / 输出 | 循环中 `[Q,D]` | 循环中 `[D,Q]`，末尾恢复 `[Q,D]` |

| 工况 | 原版 Scan | 改后 Scan | Diff / 读数 |
| --- | --- | --- | --- |
| Dense B1，Q256+256 / K1024 / KV8192 | [原综合候选](reports/idea-9/dense/control/scan.html) | [完整转置](reports/idea-9/dense/candidate/scan.html) | [原生 Diff](reports/idea-9/dense/diff.html)、[并排计数](reports/idea-9/dense/summary.json) |

**Dense 读数：** 静态 bundles **2346 → 2134（−9.04%）**，spill store **2223 → 1548（−30.36%）**，fill **2456 → 2242**；spill 分配空间 **3,727,360 → 3,076,096 B**。`vmatmul` 指令点 **256 → 192**、MRF `vpop` **1024 → 768**，但两版逻辑 matmul FLOPs 不变。

XLU 槽 **756 → 772（+2.12%）**，出现 `vxpose` 和新的 TRF 取回指令；两类 BF16 pack 合计 **288 → 320**。因此不能把源码方向调整描述成消除了物理转置。寄存器活跃性分析不可用，也不能由 spill 分配下降推算峰值 live register 数。

### 已有正确性与真机结果

CPU `interpret=True`、`[1,2,2048,128]` 的两版完整输出比较通过：输入幅值 0.02 / 1.0 时，O 最大绝对差分别为 `1.90735e-6 / 1.22070e-4`，LSE 为 `4.76837e-7 / 9.53674e-7`。这是候选间 CPU 一致性检查。见 [检查 JSON](reports/idea-9/dense/cpu_correctness.json)。

### 真机补测（job170，2026-12-03）

补入“核实 LLO timeline 配置 (4)”的最终结果：同一张 TPU v6e，JAX/JAXLIB `0.12.1`、libtpu `0.0.53.2`，固定 BF16 `[1,96,8192,128]`、causal、Q512 拆 Q256+Q256、inner K1024、完整 KV8192，输出 O。两侧源码 SHA256 与上面的静态 A/B 一致，见 [源码清单](results/job-170/source_manifest.json)。

三轮顺序为原版→新版、新版→原版、原版→新版，每个 case 独立进程，5 次预热、20 次 host 同步采样、5 次轻量 profile。下表 device 中位数取每版合并后的 **15 个完整 custom-call 样本**；host 中位数取每版 60 个同步样本。device 耗时仅使用 XPlane 的 `device_duration_ps`，不累加嵌套事件，本次未开启重度内部 bundle tracing。

| 指标 | 原综合候选 | PV 转置 plus |
| --- | ---: | ---: |
| 完整 kernel device 中位 ms | 8.977855 | **8.814055** |
| host 同步中位 ms | 9.219250 | **9.036645** |
| Issued MFU（device，918 TFLOP/s） | 22.512739% | **22.931115%** |
| Useful MFU（device，918 TFLOP/s） | 20.013767% | **20.385701%** |

三轮 device 中位数分别为 **8.977855 → 8.811065 ms**、**8.9779075 → 8.8139775 ms**、**8.975625 → 8.81794875 ms**，每轮均为新版更快。合并样本的 device 耗时降低 **1.824489%**，加速比 **1.018584×**；MFU 相对提高 **1.858395%**，Issued MFU 增加 **0.418376 个百分点**。

**真机正确性：** 两版均对独立 FP32 JAX attention reference 做完整输出比较，覆盖 `[1,2,2048,128]` 和生产 `[1,96,8192,128]`，输入幅值分别为 0.02 / 1.0。全部输出 finite，均通过 `atol=rtol=0.01`、cosine≥0.9999。生产形状两版最大绝对误差在幅值 0.02 时均为 **0.0001388043**，幅值 1.0 时均为 **0.0085272789**；本轮未输出 LSE，未做 TPU LSE 验证。

六次真机执行的源码身份、采样数和生产 LLO 已核对：原版/新版的 `vmatmul` 分别为 **256 / 192**，MRF pop 为 **1024 / 768**，与此前静态分析一致。详见 [完整实测报告](results/job-170/RESULTS.md)、[原始汇总及采样](results/job-170/transposed_flow_ab/summary.json)、[六次执行完成记录](results/job-170/transposed_flow_ab/status.json)、[真机 LLO 与原始 profile 哈希核验](results/job-170/verification.json)。此前的[排队状态快照](results/job-170/status-snapshot.json) 作为历史记录保留。

**结论：** 本配置已确认 **1.82% 的 device 耗时收益和 1.86% 的 MFU 相对提升**。静态 bundles 减少 9.04% 未同比转化为加速；循环内的转置、部分 XLU / pack 增加及更长的矩阵结果回收尾部仍存在。轻量 profile 未测得各引擎等待周期，不能将全部收益归因于某个 spill、TRF 或 MRF 指标。结论限于这个 B1 dense 配置，不外推 B2/B4、packed 或训练 step；本轮使用同任务重测的原综合候选作对照，未使用旧 job122 的 PV-only 结果。

## 13. LLOscope 读数与证据归档

尝试七至九使用 LLOscope `8d2e85a9e3646341a0c59ff1892f2724f2ccf7b4`、相同 JAX/libtpu 与 `v6e:1x1` AOT 目标。Scan、原始 Diff、源码快照、编译条件和 JSON 均保留于上述目录。

- base-2 原生 Diff 缺少可验证 `call_site`，状态为 **ambiguous**；两种转置相关比较因 kernel 名不同保留为 **removed/added**。上文是核对相同条件后选择对应 kernel 的人工并排读数，没有声称原生匹配成功。
- 这些 dump 的资源列为 `MATMUL/MATPUSH`，工具 Roofline 要求独立 `MXU` 列，故 Roofline 为 unavailable。没有从静态报告补造理论周期或 MFU。
- 静态 bundles / opcode / resource slots 分别是代码清单和排程指标；它们不等于整次运行的动态指令数、硬件周期或忙碌率，不能按减少百分比直接推算真机加速。

job171、job173、job170 的完成结果分别补入尝试七、八、九；job169 的辅助 LSE 对齐失败和重试边界在尝试八说明。每项收益均来自各自同轮对照，保留原静态记录和历史状态快照；这些百分比不直接相加为累计收益。

归档保留原始 Scan/Diff HTML、静态 JSON、配置和源码快照；完整 dump / XPlane 不入库。JSON/HTML 中的原始机器路径为历史 provenance 元数据；阅读入口使用上文的仓库相对链接。复制文件的 SHA256 和来源见 [归档清单](reports/attempts-3-to-9-provenance.json)。
