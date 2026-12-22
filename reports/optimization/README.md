# 单算子优化报告归档

**六个目标算子中，没有一项在 BS1 和 BS32 都证明了稳定的整模提速。** 六个代表用例的设备时延都缩短了，但单独替换后的 12 项整模吞吐结果中有 6 项下降。批量拷贝在 BS32 的两轮吞吐都下降。测试使用 Qwen3.8-27B BF16、TP4、910B4、vLLM-Ascend 0.30.0、CANN 9.2.1。本文复算已有实验。

[QKV 原始优化样例](../../operators/split_qkv_rmsnorm_mrope/reports/README.md) · [样例 PDF](../../operators/split_qkv_rmsnorm_mrope/reports/optimization.pdf) · [样例配对计时](../../operators/split_qkv_rmsnorm_mrope/reports/v17-model.csv)

样例是 `split_qkv_rmsnorm_mrope_kernel`。v17 的 BS1、BS32 整模吞吐分别增加 9.04% 和 6.08%，其中包含解码专用核和 QKV 前缀图两项变化。两组均保留 GDN 图回放。以下六项独立替换实验的两组都已启用 QKV 优化和 GDN 图回放。

## 六个目标算子

|报告|下载|原生 → 候选 µs|设备时延降幅|BS1 整模吞吐|BS32 整模吞吐|
|---|---|---:|---:|---:|---:|
|[L2Norm 逐头归一化](../../operators/l2norm_fwd/reports/README.md)|[PDF](../../operators/l2norm_fwd/reports/optimization.pdf)|2.21 → 2.11|+4.52%|-0.209%|-0.073%|
|[GDN Gating 门控](../../operators/fused_gdn_gating/reports/README.md)|[PDF](../../operators/fused_gdn_gating/reports/optimization.pdf)|7.36 → 3.08|+58.15%|+0.391%|-0.020%|
|[SSM Gather 状态读取](../../operators/gather_ssm_states/reports/README.md)|[PDF](../../operators/gather_ssm_states/reports/optimization.pdf)|42.09 → 35.79|+14.97%|+0.361%|-0.913%|
|[SSM Scatter 状态回写](../../operators/scatter_ssm_states/reports/README.md)|[PDF](../../operators/scatter_ssm_states/reports/optimization.pdf)|31.84 → 21.15|+33.57%|+0.457%|+0.036%|
|[门控 RMSNorm 与 SiLU](../../operators/layer_norm_fwd/reports/README.md)|[PDF](../../operators/layer_norm_fwd/reports/optimization.pdf)|4.81 → 3.44|+28.48%|+0.444%|+0.235%|
|[批量拷贝 mixed96](../../operators/batch_memcpy/reports/README.md)|[PDF](../../operators/batch_memcpy/reports/optimization.pdf)|137.31 → 53.63|+60.94%|-0.685%|-0.719%|

设备降幅按 `1 - 候选 / 原生` 计算，取 v19 第二轮反向确认的 msprof 时延中位数。前五项选择 T32 或 32 行混合精度用例。批量拷贝展示混合 96 段。设备列只表示该用例，不能按比例推算整模收益。

整模吞吐变化按 `对照总时长 / 候选总时长 - 1` 计算。六项共 156 组单卡测量、7,488 个采样窗口、64 对整模计时，输出 token 差异为零。

- 前五项每请求输入 128、输出 32 个 token，每个批量 4 对，共 40 对。
- 批量拷贝在上述请求中未触发。改用 890 输入、16 输出的跨块负载，前轮与最终确认共 24 对。表中列出最终确认。BS32 每次预计复制 768 段，按实际长度分布合成交错与分组顺序的单卡补测降幅为 22.40%、19.03%。

## 吞吐变化的可信范围

|算子|BS1 吞吐变化的 95% 区间|胜出|BS32 吞吐变化的 95% 区间|胜出|
|---|---:|---:|---:|---:|
|[L2Norm](../../operators/l2norm_fwd/reports/v19-integration.csv)|-0.816% 至 +0.427%|1/4|-0.385% 至 +0.244%|2/4|
|[GDN Gating](../../operators/fused_gdn_gating/reports/v19-integration.csv)|-0.091% 至 +0.852%|2/4|-0.177% 至 +0.139%|2/4|
|[SSM Gather](../../operators/gather_ssm_states/reports/v19-integration.csv)|-2.574% 至 +3.496%|3/4|-1.916% 至 +0.100%|2/4|
|[SSM Scatter](../../operators/scatter_ssm_states/reports/v19-integration.csv)|+0.232% 至 +0.697%|4/4|-0.199% 至 +0.279%|2/4|
|[门控 RMSNorm](../../operators/layer_norm_fwd/reports/v19-integration.csv)|+0.337% 至 +0.548%|4/4|-0.059% 至 +0.526%|3/4|
|[批量拷贝](../../operators/batch_memcpy/reports/v19-integration.csv)|-2.915% 至 +2.524%|3/6|-1.153% 至 -0.115%|3/6|

表中区间来自历史配对实验的分块重采样。点击算子名查看逐对计时。每档样本量较小，前五项每档只有两个平衡块。区间跨零时，当前数据无法确认提升或下降的方向。

- **BS1** 只有 SSM Scatter 和门控 RMSNorm 在 4 对中均胜出且区间高于零。
- **BS32** 前五项的区间都跨零。SSM Gather 的点估计为 -0.913%，4 对中有 2 对更快。批量拷贝前轮为 -0.335%，最终为 -0.719%，两轮区间均低于零，不支持为提速默认启用这一替换。
- **耗时位置** 最终 BS32 下，SSM Gather 与批量拷贝分别使平均整批时长增加 25.66 和 41.26 ms。首 token 时延分别变化 -1.642 和 +0.056 ms，后续每 token 时延分别增加 0.983 和 1.719 ms。未保留这些配对运行的同轮整模时间线，无法断定是桥接、同步、通信还是其他操作导致变化。

## 长序列能归给哪些优化

下表按 [v30 同轮计时](v30-model.csv)复算。每请求输出 16 个 token，两种方案均对照已有 QKV 与 GDN 图的第 5 组。第 19 组按形状选择六项目标的实现、融合和布局优化。第 3 组完整方案还包含图输入合并、图回放调度、残差归一化、下一层预投影及通信重叠。

|输入与批量|每组对数|算子与布局|最低单轮|完整方案|最低单轮|
|---|---:|---:|---:|---:|---:|
|4096 · BS1|6|+4.17%|+2.34%|+38.66%|+32.81%|
|4096 · BS32|4|+1.55%|+1.21%|+39.02%|+38.53%|
|8192 · BS1|6|+1.38%|-0.17%|+35.66%|+34.65%|
|8192 · BS32|4|+0.88%|+0.43%|+36.95%|+36.75%|

[调度计数](v30-layout.csv)显示，两个 BS32 长序列用例的整批 32 行 QKV 和 GDN 解码步数都为零。不能假定六个独立核全部命中，也不能把完整方案的 30% 以上收益归给这六项。后续独立重建的 [20 对交付验收](../../evidence/delivery.json)是另一批运行。

## 其他相关算子

- [AddRMSNorm5120](../../operators/add_rms_norm/reports/README.md) 覆盖 v22 舍入模式、v23 的 512 行反例，及 v30 的 17 种形状 × 4 卡。v30 以旧版自研实现为对照，仅 5248 行在四卡均更快。

## 从独立算子到组合优化

1. **v17 单项初测**。早期归约和门控实现中，L2Norm 和门控 RMSNorm 的精度反例保存在各自 `v17.json` 的 `rejected_checks` 中。通过后的设备窗口、主机提交与组尾同步摊销耗时单独列出。
2. **v18 融合**。[独立微测和整模对照](v18-fusion.json)中，BF16 T32 由 6 个任务降至 1 个。只做解码融合的 i1、i32 两组吞吐分别变化 -1.88%、-0.10%。u1、u32 还启用归一化、状态读写和图输入合并，分别提升 16.82%、5.03%。
3. **v19 独立确认**。主仓 CannBot 工作流提交为 `3ed28649926e25b3ff425b049334026ec2a64d92`，Codex 参与候选执行。六项合计 156 组，其中两轮各筛选 44 组、反向复测 32 组，另有 4 组 768 段复制。每个实现每组 6 次预热、24 个 msprof 采样窗口。累计检查 3,767,437,920 字节，无差异。总数含重复检查与保护区。
4. **v20 长输入融合**。[布局转换与归一化](v20-fusion.json)中，3969 行的设备任务数由 5 缩至 1，窗口耗时从 111.74 µs 降至 38.21 µs。

## 离线复核

在仓库根执行以下命令，使用 Python 3.11 或 3.12 标准库即可。

```bash
python3 -I -B reports/optimization/verify.py
```

[归档清单](SHA256SUMS)锁定本次公开的报告和数据。[原始文件索引](sources.csv)记录取数文件的相对归档路径、大小与完整 SHA-256。历史证据只发布测量字段，索引中的原始运行文件不随仓库发布。单卡 JSON 中的 `samples_us` 保存每个窗口的任务合计，`ops` 按任务名聚合，分项中位数不能直接相加。整模 CSV 的 `ref_wall_ms` 与 `trial_wall_ms` 以空格分隔、按相同序号配对。历史来源中的 `solo1` 和 `solo32` 一次评估五项，token 校验计数按整个运行记录。

交付复测见[独立算子验收](../../benchmarks/operator/README.md)。该阶段更换了部分输入，且测量整次调用，历史设备窗口的结果不能直接替换交付时延。
