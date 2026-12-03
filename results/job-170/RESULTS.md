# 完整转置数据流：TPU 实测对照

新版device median由 8.977855 ms降至 8.814055 ms，耗时变化 -1.824489%，MFU相对变化 +1.858395%。三轮均为新版更快，两版真机全量输出检查通过。

## 1. 计算与测量条件

单个真实 TPU v6e，BF16 [1,96,8192,128]，causal，Q512 分两个 Q256，KV1024，full KV8192；两版 tiling 不变。
JAX/jaxlib 0.12.1、libtpu 0.0.53.2。原版和候选源码 SHA256 与此前 LLOscope 比较一致。
原版每个子块：QK [256,128]@[128,1024]，PV [256,1024]@[1024,128]。
新版每个子块：KQᵀ [1024,128]@[128,256]，VᵀPᵀ [128,1024]@[1024,256]，累加器保持 [128,256]，最后恢复输出方向。
Grid 为 [1,96,16]，每个 head 的16个父Q块遍历1,1,2,2,…,8,8个KV块；每次更新包含两个Q子块。两版 issued logical matmul FLOPs 均为1,855,425,871,872，causal useful FLOPs 均为1,649,468,768,256。

## 2. 真机正确性

独立 FP32 JAX attention reference，precision=HIGHEST，按32个query分块，检查全部输出元素；不是两份候选互相比较，也不是抽样检查。

| 版本 | shape | 输入幅值 | 最大绝对差 | cosine | allclose |
|---|---|---:|---:|---:|---|
| before | 1,2,2048,128 | 0.02 | 0.000124 | 0.999999 | True |
| before | 1,2,2048,128 | 1 | 0.006938 | 0.999998 | True |
| before | 1,96,8192,128 | 0.02 | 0.000139 | 1.000000 | True |
| before | 1,96,8192,128 | 1 | 0.008527 | 0.999999 | True |
| after | 1,2,2048,128 | 0.02 | 0.000124 | 0.999999 | True |
| after | 1,2,2048,128 | 1 | 0.006938 | 0.999999 | True |
| after | 1,96,8192,128 | 0.02 | 0.000139 | 1.000000 | True |
| after | 1,96,8192,128 | 1 | 0.008527 | 0.999999 | True |

全部输出finite，逐元素atol=rtol=0.01、cosine≥0.9999。比较的是O，未对本轮未输出的LSE作TPU验证。

## 3. 计时与加速比

三轮顺序为原版→新版、新版→原版、原版→新版。每case独立TPU进程，5次预热、20次同步host计时、5次轻量profile。共计每版60个host样本、15个device样本。没有开启重度内部bundle tracing。
Device时间只取XPlane的device_duration_ps，对应完整Pallas custom-call；不使用event.duration_ps兜底，不相加嵌套事件。Host时间含dispatch与同步，单独列出。

| 版本 | device median ms | mean ms | min ms | std ms | p5 ms | p95 ms | host median ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| before | 8.977855 | 8.977030 | 8.971361 | 0.002869 | 8.971488 | 8.981045 | 9.219250 |
| after | 8.814055 | 8.813967 | 8.808516 | 0.003046 | 8.810114 | 8.818867 | 9.036645 |

新版设备耗时变化：-1.824489%。加速比（原版/新版）：1.018584×。

每轮设备median（ms）：

- 原版：8.977855, 8.9779075, 8.975625
- 新版：8.811065, 8.8139775, 8.81794875

## 4. MFU

沿用本工作区历史918 TFLOP/s峰值约定，MFU=逻辑matmul FLOPs/(device median秒×918e12)×100%。Issued和Useful口径分别列出；它们不是测得的MXU-active时间比例。更换峰值约定会改变绝对百分比，但不会改变两版相对收益。

| 版本 | Issued MFU % | Useful MFU % |
|---|---:|---:|
| 原版 | 22.512739 | 20.013767 |
| 新版 | 22.931115 | 20.385701 |

MFU相对变化：1.858395%。

## 5. 对静态分析的验证边界

此前静态LLO显示：bundle2346→2134，vmatmul256→192，spill store2223→1548，XLU槽位756→772；KV循环内仍有V转置，最后矩阵发射后尾部162→204个bundle。
本轮真机重新编译的六份生产LLO再次核对：vmatmul原版256、新版192；MRF pop原版1024、新版768，均与此前静态分析一致。
本轮device time可以检验整体收益是否兑现，但轻量profile没有测得各引擎等待周期，不能把耗时变化直接归因于某一个spill、TRF或MRF指标。
正确性和MFU结论限定于这个固定配置，不外推B2/B4、packed数据或训练step。

## 6. 原始证据

- [汇总JSON](transposed_flow_ab/summary.json)
- [成功状态](transposed_flow_ab/status.json)
- [上传源码哈希](source_manifest.json)
- [六次执行与真机LLO核验](verification.json)
- 每轮目录中的result.json、device_timing.json、profile/*.xplane.pb及jf最终LLO保留完整数据。
- 这是本轮重新测量的原版与新版对照，没有使用旧job122的PV-only数据代替基线。
