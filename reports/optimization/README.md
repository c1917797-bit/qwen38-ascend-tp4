# 单算子优化报告归档

以下五项在 v19 做过相同模型配置的单独替换实验。每份报告保留了候选变化、未通过的精度检查或性能回退、单卡 msprof 对照、单独接入 vLLM-Ascend 后的配对时延。原始记录来自既有实验，本次归档仅重新计算指标。

**单算子设备时延与整模吞吐分开看。** 单卡 T32 代表一次处理 32 个 token，状态算子选择 32 行混合精度用例。模型使用 Qwen3.8-27B BF16、TP4、910B4、CANN 9.2.1 和 vLLM-Ascend 0.30.0，每请求 128 输入、32 输出。原生组与候选组都保留已有 QKV 优化及 GDN 图回放，只有被测算子切换。每个批量 4 对，五项共 40 对，全部输出 token 一致。

|报告|下载|原生 → 候选 µs|设备时延降幅|BS1 吞吐变化|BS32 吞吐变化|
|---|---|---:|---:|---:|---:|
|[L2Norm 逐头归一化](../../operators/l2norm_fwd/reports/README.md)|[PDF](../../operators/l2norm_fwd/reports/optimization.pdf)|2.21 → 2.11|+4.52%|-0.209%|-0.073%|
|[GDN Gating 门控](../../operators/fused_gdn_gating/reports/README.md)|[PDF](../../operators/fused_gdn_gating/reports/optimization.pdf)|7.36 → 3.08|+58.15%|+0.391%|-0.020%|
|[SSM Gather 状态读取](../../operators/gather_ssm_states/reports/README.md)|[PDF](../../operators/gather_ssm_states/reports/optimization.pdf)|42.09 → 35.79|+14.97%|+0.361%|-0.913%|
|[SSM Scatter 状态回写](../../operators/scatter_ssm_states/reports/README.md)|[PDF](../../operators/scatter_ssm_states/reports/optimization.pdf)|31.84 → 21.15|+33.57%|+0.457%|+0.036%|
|[门控 RMSNorm 与 SiLU](../../operators/layer_norm_fwd/reports/README.md)|[PDF](../../operators/layer_norm_fwd/reports/optimization.pdf)|4.81 → 3.44|+28.48%|+0.444%|+0.235%|

五项合计 116 组单卡测量、5,568 个 msprof 采样窗口。表中设备降幅取第二轮反向确认的中位数，按 `1 - 候选 / 原生` 计算。整模吞吐按 `对照总时长 / 候选总时长 - 1` 计算。五项 BS32 吞吐区间均跨过零，未证明每个算子单独接入后均有稳定加速。

## 三项使用不同对照条件的报告

- [batch_memcpy](../../operators/batch_memcpy/reports/README.md) 在标准用例未触发。改用 890 输入、16 输出的跨块负载，保留 40 组设备测量以及 24 对整模计时。768 段补测根据真实直方图合成地址顺序。
- [QKV](../../operators/split_qkv_rmsnorm_mrope/reports/README.md) 将 run-v10、v11 的通用算子实验与 v12 至 v17 模型适配分开。保留严格 FP32 阈值失败记录和后续 BF16 逐位检查。
- [AddRMSNorm5120](../../operators/add_rms_norm/reports/README.md) 覆盖 v22 舍入模式、v23 的 512 行反例，及 v30 的 17 种形状 × 4 卡。v30 以旧版自研实现为对照，仅 5248 行在四卡均更快。

## 从独立算子到组合优化

1. **v17 单项初测**。早期归约和门控实现中，L2Norm 和门控 RMSNorm 的精度反例保存在各自 `v17.json` 的 `rejected_checks` 中。通过后的设备窗口、主机提交与组尾同步摊销耗时单独列出。
2. **v18 融合**。[独立微测和整模对照](v18-fusion.json)中，BF16 T32 由 6 个任务降至 1 个。只做解码融合的 i1、i32 两组吞吐分别变化 -1.88%、-0.10%。u1、u32 还启用归一化、状态读写和图输入合并，分别提升 16.82%、5.03%。
3. **v19 独立确认**。主仓 CannBot 工作流提交为 `3ed28649926e25b3ff425b049334026ec2a64d92`，Codex 参与候选执行。六项合计 156 组，其中两轮各筛选 44 组、反向复测 32 组，另有 4 组 768 段复制。每个实现每组 6 次预热、24 个 msprof 采样窗口。累计检查 3,767,437,920 字节，无差异。总数含重复检查与保护区。
4. **v20 长输入融合**。[布局转换与归一化](v20-fusion.json)中，3969 行的设备任务数由 5 缩至 1，窗口耗时从 111.74 µs 降至 38.21 µs。
5. **v30 整模组合**。[历史四组负载的配对时延](v30-model.csv)同时包含第 19 组算子及布局与第 3 组完整方案，两组均对照已有 QKV 和 GDN 图。完整方案包含图调度、提前投影、残差归一化和通信重叠。后续独立重建的 [20 对交付验收](../../evidence/delivery.json)是另一批运行，不能相互拼接或归因给单个核。

## 离线复核

在仓库根执行以下命令，使用 Python 3.11 或 3.12 标准库即可。

```bash
python3 -I -B reports/optimization/verify.py
```

[归档清单](SHA256SUMS)锁定本次公开的报告和数据。[原始文件索引](sources.csv)记录取数文件的相对归档路径、大小与完整 SHA-256。历史证据只发布测量字段，索引中的原始运行文件不随仓库发布。单卡 JSON 中的 `samples_us` 保存每个窗口的任务合计，`ops` 按任务名聚合，分项中位数不能直接相加。整模 CSV 的 `ref_wall_ms` 与 `trial_wall_ms` 以空格分隔、按相同序号配对。历史来源中的 `solo1` 和 `solo32` 一次评估五项，token 校验计数按整个运行记录。

交付复测见[独立算子验收](../../benchmarks/operator/README.md)。该阶段更换了部分输入，且测量整次调用，历史设备窗口的结果不能直接替换交付时延。
