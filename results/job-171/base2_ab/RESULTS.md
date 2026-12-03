# 三行 base-2 改写：TPU 真机 A/B 实测

日期：2026-12-03。共享 TPU 任务：171。

同一任务、同一 TPU 上，改前设备耗时 **8.981792 ms**，改后 **8.793064 ms**，耗时变化 **-2.101%**，吞吐比 **1.02146×**。
这些数值来自本次 XPlane 的 `device_duration_ps`，没有使用历史任务作为对照。

## 1. 固定计算与源码

- BF16 dense causal forward，B1/H96/S8192/D128；Q512 分成两个 Q256；K1024；全 KV8192 驻留；`sm_scale=1/sqrt(128)`；`return_lse=False`。
- JAX/JAXLIB 0.12.1，libtpu 0.0.53.2；设备：['TPU v6 lite']。
- 两份 kernel 在第 96、99、100 行变化，SHA256 已由提交前、TPU 上、下载后核对。
- Grid 为 `[1,96,16]`，每个 Q program 的 KV 循环次数依次为 `[1,1,2,2,...,8,8]`。
- 每次 KV 迭代有两个 QK `[256,128]@[128,1024]` 和两个 PV `[256,1024]@[1024,128]`，每个 dot 为 67,108,864 FLOPs。
- 两类 dot 各执行 13,824 次；总发射逻辑 matmul FLOPs 为 1,855,425,871,872，有用 causal matmul FLOPs 为 1,649,468,768,256。
- FLOPs 按源码循环计算；参考使用独立 NumPy FP32 实现，未以 Pallas custom-call 的 XLA cost_analysis 数值作为 FLOPs。

```diff
-    scores *= sm_scale
+    scores *= sm_scale * math.log2(math.e)
-    probabilities = jnp.exp(scores - m_next[:, None])
-    alpha = jnp.exp(m_previous - m_next)
+    probabilities = jnp.exp2(scores - m_next[:, None])
+    alpha = jnp.exp2(m_previous - m_next)
```

## 2. 正确性

小规模 B1/H2/S2048/D128、输入 scale=1.0：与 FP32 causal attention 全行比较。
生产规模：对均匀采样及 Q/K 边界处的查询行、全部 96 个 head 做 FP32 参考比较；同时检查全部输出为有限值。

| 测试 | 改前最大绝对误差 | 改后最大绝对误差 | 改前 cosine | 改后 cosine |
|---|---:|---:|---:|---:|
| 小规模全量参考 | 0.0069379807 | 0.0069379807 | 0.9999979209 | 0.9999979208 |
| 生产规模采样参考 | 0.00013500452 | 0.00013500452 | 0.9999994828 | 0.9999994828 |

改前/改后完整生产输出共 100,663,296 个元素比较通过：最大绝对差 7.6293945e-06，平均绝对差 1.4289981e-12，cosine 0.999999999997，relative L2 2.2448042e-06；有 319 个元素存在浮点差异。
阈值为 atol=rtol=0.01、cosine ≥0.9999。两侧输入哈希相同。

## 3. 耗时与重复性

顺序 AB、BA、AB、BA，四轮配对；每次独立子进程，10 次预热、30 次同步主机计时、10 次 profiler 调用。每侧共有 40 个设备样本。
主比较值取四次运行的设备中位数再取中位数，避免单次采样或执行顺序影响。

| 轮次 | 改前设备中位数 ms | 改后设备中位数 ms | 耗时减少 |
|---|---:|---:|---:|
| 1 | 8.983825 | 8.793463 | +2.119% |
| 2 | 8.980223 | 8.802489 | +1.979% |
| 3 | 8.981262 | 8.789861 | +2.131% |
| 4 | 8.982321 | 8.792665 | +2.111% |

配对耗时减少范围为 +1.979% 至 +2.131%，中位数为 +2.115%。这是四轮重复观察，未将每次 trace 内的重复调用视为独立实验来夸大统计置信度。

| 全部设备样本统计 ms | 改前 | 改后 |
|---|---:|---:|
| min_ms | 8.977581 | 8.779551 |
| median_ms | 8.981804 | 8.792344 |
| mean_ms | 8.982169 | 8.793634 |
| std_ms | 0.002188 | 0.007198 |
| p5_ms | 8.978959 | 8.782217 |
| p95_ms | 8.986230 | 8.805301 |
| max_ms | 8.987129 | 8.808744 |

主机同步中位数：改前 9.201190 ms，改后 9.010859 ms。主机同步计时包含 Python/dispatch/同步开销，MFU 使用设备计时。

## 4. MFU

MFU = 有用 matmul FLOPs / (设备耗时 × BF16 peak)。另列发射逻辑 FLOPs 对应利用率，包含 causal tile 边界多算的部分。

| 峰值口径 | 指标 | 改前 | 改后 | 百分点变化 |
|---|---|---:|---:|---:|
| 918.0 TFLOPS | 有用 MFU | 20.0050% | 20.4344% | +0.4294 |
| 918.0 TFLOPS | 发射逻辑 FLOPs 利用率 | 22.5029% | 22.9859% | +0.4830 |
| 946.7 TFLOPS | 有用 MFU | 19.3985% | 19.8149% | +0.4164 |
| 946.7 TFLOPS | 发射逻辑 FLOPs 利用率 | 21.8207% | 22.2890% | +0.4683 |

918 TFLOPS 延续此前实验口径；946.7 TFLOPS 为该 TPU v6 Lite 的 XPlane 硬件规格口径。它们是相同测量下的不同分母。
这些数值是 FLOPs/时间计算的利用率，不能解释为硬件计数器测得的 MXU busy 时间占比。

## 5. 对性能变化的解释

此前独立 AOT/LLOscope 对比中，显式换底乘法从 576 处变为 0，vexp2 与 vmatmul 数目不变；VALU used slots 减少 9.73%，scheduled bundles 减少 4.43%，spill/fill 静态位点增加 1.26%。
真机 A/B 给出整个 kernel 的实际净效果；不能用静态 bundle 降幅直接替代真机收益，也不能仅凭整体耗时分离 VALU、MXU、spill 各自贡献。
本次没有改 tiling、循环、matmul、mask 或 memory layout。性能结论只覆盖上述固定前向配置。

## 6. 原始证据

- [结构化汇总](summary.json)：全部轮次的设备与主机原始样本、源码哈希、正确性、MFU。
- `round_*/device_timing.json`：目标 custom-call 的原始 `device_duration_ps`、完整外层事件和硬件元数据。
- `round_*/profile/plugins/profile/*/*.xplane.pb`：原始 profiler 数据；同目录保留 trace.json.gz。
- `round_1_before/` 与 `round_1_after/`：参考比较结果、selected outputs、StableHLO、compiled HLO。
- [改前源码](source/before/rpa_q_subchunks_probe.py) / [改后源码](source/after/rpa_q_subchunks_probe.py)。
- [执行脚本](benchmark_base2_tpu.py)。
- [下载及样本校验](../artifact_verification.json)：53 个远端文件大小、下载后本地 SHA256、三行源码差异，以及 80 个设备样本与原始事件元数据的一致性。
