# 首轮 KV 特化：TPU 实测 A/B

本页为原始实测报告的可移植副本：本机链接已改为仓库相对链接，原始 XPlane 不入库，对应链接指向哈希记录。

作业 **173**，TPU **TPU v6 lite**。旧版为转置数据流，新版在其上拆出并特化第一个 KV 更新。三轮设备中位数均为新版更快。
合并15次设备事件的中位数：8.818056 → 8.710185 ms；设备耗时降低 +1.223%，issued MFU 相对变化 +1.238%。

## 1. 固定计算与比较边界

BF16 `[1,96,8192,128]`，FP32 累加，causal，Q512 分成两个 Q256，内部 KV1024、驻留完整 KV8192，grid `(1,96,16)`。固定 `sm_scale=1/sqrt(128)`；计时返回 O，不额外返回 LSE。
两版均有 1,536 个 Q 程序、6,912 次 KV 更新；新版是 1,536 次特化首轮与 5,376 次后续更新。

| 操作（每个 Q256 子块） | 张量形状 | 每次 FLOPs | 全 workload 调用次数 |
|---|---|---:|---:|
| QK | `[1024,128] @ [128,256]` | 67,108,864 | 13,824 |
| PV | `[128,1024] @ [1024,256]` | 67,108,864 | 13,824 |

两版 issued 矩阵 FLOPs 均为 **1,855,425,871,872**；精确 causal useful 矩阵 FLOPs 均为 **1,649,468,768,256**。独立 pure-JAX 参考计算 dense masked matmul，其 XLA cost analysis 保存在 manifest，不能与 causal issued 分子直接等同。
JAX/jaxlib `0.12.1`、libtpu `0.0.53.2`；两版与上一轮 LLOscope 使用同一源码 SHA256。编译、输入构造和参考计算均在计时之外。

## 2. 正确性

小形状 `[1,1,2048,128]`，输入 normal×0.02 和 normal×1.0：两版完整 O、LSE 与独立 pure-JAX FP32 HIGHEST 参考比较；另做两版间比较，全部通过。H=1满足现有可选LSE输出BlockSpec的TPU对齐约束；生产计时与全量参考使用原H=96且仅返回O。
生产形状使用同一 seed=0、normal(FP32)×0.02 再转 BF16 的输入，完整输出 A/B 比较通过；独立参考按128个Q行分块，覆盖全部8192行、全部96个head，逐块验证。阈值为 atol=rtol=0.01 且 cosine>0.9999，完整 finite 检查通过。

| 生产全量参考 | 最大绝对误差 | 最低分块 cosine |
|---|---:|---:|
| before | 0.00013566017150878906 | 0.9999891519546509 |
| after | 0.00013566017150878906 | 0.9999891519546509 |

## 3. 实测耗时

Host 同步计时分三轮 ABBA/BAAB，每个测量块先 warmup 5 次再测20次，共每版120个样本；每次 block_until_ready。它包含 host dispatch，主结论使用下面单独采集的设备事件。

| 版本 | host median ms | device min ms | device median ms | device mean ms | device std ms | device p5 ms | device p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| before | 9.022939 | 8.809717 | 8.818056 | 8.817179 | 0.003276 | 8.811966 | 8.821109 |
| after | 8.915880 | 8.705026 | 8.710185 | 8.710535 | 0.004200 | 8.705036 | 8.717495 |

设备采集共三轮，每轮先 warmup，再每版5次调用；执行顺序为 before→after、after→before、before→after。每版共15个完整目标 custom-call，全部从原始 XPlane 的 TPU `XLA Ops` 读取正值 `device_duration_ps`；未用 host 事件宽度或内部 bundle 数推断耗时。

| 轮次 | before median ms | after median ms | 设备耗时降低 |
|---|---:|---:|---:|
| 1 | 8.814311 | 8.709429 | +1.190% |
| 2 | 8.819028 | 8.710185 | +1.234% |
| 3 | 8.818362 | 8.712141 | +1.205% |

## 4. MFU

| 版本 | issued MFU（918 历史口径） | useful MFU（918） | issued MFU（XPlane峰值） | useful MFU（XPlane峰值） |
|---|---:|---:|---:|---:|
| before | 22.921% | 20.376% | 22.226% | 19.759% |
| after | 23.205% | 20.629% | 22.501% | 20.003% |

按918口径 issued MFU 增加 **0.284 个百分点**；按XPlane峰值增加 **0.275 个百分点**。两种分母下相对提高均为 +1.238%。
三份原始XPlane均报告 `peak_teraflops_per_second=946.7`。`summary.json`保留原研究/issue489 的918 BF16 TFLOP/s口径，另在`profiler_peak_mfu.json`按实测profile报告的946.7 TFLOP/s重算，两套分母不混用。
`MFU = 矩阵 FLOPs / (完整 kernel 设备秒数 × 所选峰值 FLOPs/s)`，不是硬件 MXU-active 周期比例。原始 plane 硬件信息保存在各轮 device_events.json。

## 5. 如何解释结果

上一轮静态证据确认首轮省去 alpha 与旧状态缩放/合并；按源码次数加权的 vmul 约减少1.44%。同时后续体调度、fill、spill 和分配均发生变化。
本轮完整设备时间可以验证整体净收益；仅凭这些测量仍不能把全部变化唯一归因于某一类乘法、某个 spill 或某段 MXU 等待。没有采集会产生海量事件的内部逐指令 trace。
三轮设备中位数均为新版更快。 当前为同一作业的三轮结果，尚未证明跨作业、输入尺度或其它 batch 的普遍收益。

## 6. 原始证据

- [测量 summary.json](first_kv_ab/summary.json)
- [XPlane峰值口径 MFU](profiler_peak_mfu.json)
- [完整正确性、环境、host样本及设备采集记录](first_kv_ab/manifest.json)
- [提交及上传源码清单](source_manifest.json)
- 第1轮：[原始 XPlane的哈希记录](verification.json) / [解码事件和 per-op 汇总](first_kv_ab/profile_round_0/device_events.json)；SHA256 `e60989c131ebce4300784df1cc5120e5b754ffc2eb8701b6b0d8546b30732e94`。
- 第2轮：[原始 XPlane的哈希记录](verification.json) / [解码事件和 per-op 汇总](first_kv_ab/profile_round_1/device_events.json)；SHA256 `614b11ec937a60c8c33b7b6be42f3d07a13e2902e5bca84c676b9faaa7d952de`。
- 第3轮：[原始 XPlane的哈希记录](verification.json) / [解码事件和 per-op 汇总](first_kv_ab/profile_round_2/device_events.json)；SHA256 `9a7bef6f672884bafdc94450c9d3a4a53cf62f22fde693b5e652f4a519947237`。
- [TPU测试脚本](first_kv_ab/sources/run_first_kv_tpu_ab.py) / [提交源码及重试记录](source_manifest.json)
- [之前的 LLOscope 静态对比](../../reports/idea-8/dense/summary.json)

实际执行：通过既有 WSL SkyPilot 登录提交 `experiments/first_kv_tpu_ab_job.yaml --yes --detach-run`，作业173。任务在TPU运行 `timeout --signal=TERM --kill-after=15s 1800 .venv/bin/python -u experiments/run_first_kv_tpu_ab.py`。
采集 flags：`--xla_enable_custom_call_region_trace=true --xla_xprof_register_llo_debug_info=true --xla_tpu_use_enhanced_launch_barrier=true`。

本地审核：`node experiments/summarize_first_kv_tpu.mjs artifacts/first_kv_tpu_20261203/job_173` 核对源文件与原始 XPlane 哈希、事件数量、设备中位数、MFU公式与全量正确性覆盖，再生成本报告。

辅助校验修正记录：首次作业169在H=2返回可选LSE时，被TPU的rank-3输出BlockSpec对齐检查拒绝，没有产生性能数据。本次将该辅助O/LSE检查改为H=1；生产H=96、仅返回O的计时配置和两版kernel源码均未改变。失败manifest保留在上级目录。
