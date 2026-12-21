# Qwen3.8-27B BF16 · Ascend 910B4 TP4

四卡长输入推理的 Ascend C 算子、PyTorch 桥、GDN 图回放与跨层通信重叠实验。包含独立验证程序和两次运行的脱敏记录。无需原开发环境的账号、调度器或其他代码仓库即可复核已发布的性能数据。

## 用一条命令复算

普通电脑使用 Python 3.11 或 3.12 即可。只用标准库，无需安装 Torch 或连接设备。

```bash
git clone https://github.com/c1917797-bit/qwen38-ascend-tp4.git
cd qwen38-ascend-tp4
python -I -B verify.py
```

预期末两行如下。

```text
PASS  20/20 pairs   pooled 36.93%   min 32.70%
Recorded token mismatches: 0 / 23,488
```

用 `python -I -B verify.py --json` 查看每轮收益。脚本校验两份清单、被测源码、四个 rank 的记录、原生输出摘要和完整配对，然后用原始纳秒数重新判定。任一检查失败即以非零状态退出。离线检查只能核实记录的一致性。重新检验算子输出字节和实际设备性能需要运行下方的真机流程。

## 实测结果

单批同时提交，输入长度按每个请求计算，输出固定为每请求 16 个 token。计时覆盖 Prefill 和 Decode，不含装载模型、预热、图捕获、性能采样和 HTTP 传输。以下为同一引擎内交错配对的平均整批时延与吞吐收益。

|每请求输入|BS|配对|对照毫秒|候选毫秒|合并吞吐增幅|最低单轮|
|---:|---:|---:|---:|---:|---:|---:|
|4096|1|6|1532.18|1145.77|33.72%|32.70%|
|4096|32|4|23717.57|17187.80|37.99%|37.55%|
|8192|1|6|2222.01|1647.43|34.88%|33.36%|
|8192|32|4|44868.49|32821.64|36.70%|36.43%|

**性能对照**为已有 QKV 优化和整批 GDN 图策略的第 5 组，**候选**为组合优化的第 3 组。第 1 组原生 eager 提供数值参考。第 19 组与第 21 组分别用于观察算子与布局、上版实现。表中增幅只适用于完整组合和已测的离线负载，无法归因于某个独立内核。

每次生成使用相同输入和不同缓存盐。逐对检查 `10 × 对照纳秒 >= 13 × 候选纳秒`。汇总时分别累加两组用时，再计算 `对照总用时 / 候选总用时 - 1`。长序列验证记录覆盖 93,239,967,744 个 QKV BF16 元素，23,488 个对比 token 均与原生一致。输入由确定性 ID 生成器产生，未用问答质量集或在线服务做评测。

[每轮原始时延 CSV](evidence/rebuild/pairs.csv) · [本轮汇总](evidence/rebuild/verification.json) · [本轮明细](evidence/rebuild/results/) · [独立历史参考](evidence/reference/results/)

## 在自己的 910 上重跑

### 1. 准备相同环境

- Linux aarch64、四张 Ascend 910B4、HCCS、正式 vLLM 与 vLLM-Ascend 0.30.0、CANN 9.2.1。预检时固定 BF16、TP4、确定性 SUM、无推测解码。
- 按 [镜像准备](tools/IMAGE.md) 设置 `Q38_RUNTIME` 并安装仓内包装器。使用现有正式容器或解包目录。需要自行准备有权使用的 Qwen3.8-27B BF16 权重、驱动和镜像。
- 完整 Git 工作树、Git、Bash、CMake、GNU 工具链、g++、binutils 及上游依赖。构建细节见 [BUILD.md](BUILD.md)。构建目录须为仓库外的新路径，路径不含空格。
- 历史设备验证的模型配置、分词器、权重索引及镜像摘要见 [环境记录](evidence/environment.json)。其他权重或调度形状不可沿用本次成绩。

### 2. 从公开源码构建

下列命令在仓库根执行。先把模型路径和镜像目录换成自己机器上的实际路径。上游首次构建需要其第三方依赖和包下载源。有准备好的第三方依赖目录时设置 `Q38_OPS_DEPS`。

```bash
export MODEL=/opt/models/Qwen3.8-27B
export Q38_RUNTIME=/var/tmp/q38-image-01
export Q38_BUILD_ROOT=/var/tmp/q38-build-01
export Q38_OPS_SOURCE=/var/tmp/q38-ops-transformer
git init -q "$Q38_OPS_SOURCE"
git -C "$Q38_OPS_SOURCE" fetch --no-tags --depth=1 \
    https://gitcode.com/cann/ops-transformer.git \
    db36b2181ed0a6d11096d94adf8709572035e81c
bash reproduce.sh check
bash reproduce.sh build
```

构建脚本只从固定提交导出上游代码，在独立目录应用本仓的 QKV 修改。该路径在 910B4 上重建出与测试输入相同的七块 QKV 对象和 15 个外置设备对象。7 个桥的部分路径内嵌于动态库，重建后需要生成新验证记录。仓内不含预编译设备对象、动态库、模型、私有 A/B 日志或原始 token。

### 3. 运行预检和四组整模验证

设备必须由调用者分配，脚本继承设备映射。若已有独立的四卡运行时段，可在完成构建后连续执行以下命令。

```bash
Q38_ENABLE=1 bash reproduce.sh all
```

在共享机器上，将下面每一行分别交给调度器。按顺序执行，前一阶段成功并释放设备后再运行下一阶段。每次传入相同的 `MODEL`、`Q38_RUNTIME` 和 `Q38_BUILD_ROOT`。此方式与上面的 `all` 二选一。

```bash
# 单卡，分别验证 12 和 111 个用例
Q38_ENABLE=1 bash reproduce.sh probe14
Q38_ENABLE=1 bash reproduce.sh fixprof
# TP4，原生、候选、独立原生复跑
Q38_ENABLE=1 bash reproduce.sh verifyA
Q38_ENABLE=1 bash reproduce.sh verifyB
Q38_ENABLE=1 bash reproduce.sh perfA
# 无设备，核对桥接库、状态、日志和预检结果
Q38_ENABLE=1 bash reproduce.sh preflight
# TP4，每个负载独立执行
Q38_ENABLE=1 bash reproduce.sh b4s
Q38_ENABLE=1 bash reproduce.sh b8s
Q38_ENABLE=1 bash reproduce.sh b4b
Q38_ENABLE=1 bash reproduce.sh b8b
# 无设备，重算本次新结果
Q38_ENABLE=1 bash reproduce.sh matrix
```

保留 `$Q38_BUILD_ROOT/runtime/results` 和 `logs` 作为私有证据。检查器要求新桥已在四个进程中实际加载、实测张量和状态逐位一致、所有输出 token 相同、同一构建的 20 对计时每轮均达到 30%。脚本不覆盖旧结果。运行中止后保留失败目录，先排除问题，再使用新的构建目录。结束实验进程后，正式镜像无需恢复补丁。

## 代码入口

|目录或文件|内容|
|---|---|
|[ascend](ascend/) 与 [fix](fix/)|QKV、L2Norm、GDN Gating、SSM Gather/Scatter、门控 RMSNorm、批量拷贝及桥接|
|[norm30](norm30/) 与 [ahead23.py](ahead23.py)|按实际行数选择 AddRMSNorm，提前执行下一层输入投影|
|[cross_tp_fast.py](cross_tp_fast.py) 与 [pipe_flow.py](pipe_flow.py)|分段异步 SUM、跨层调度、限制在途尾段|
|[gdn30.py](gdn30.py) 与 [tail24](tail24/)|按实际解码宽度回放，逐卡核对卷积和 SSM 状态|
|[rebuild31-preflight](rebuild31-preflight/) 与 [bench](bench/)|生成本次桥的验证记录，交错运行并复算逐轮时延|

## 离线回归测试

```bash
python -I -B -m unittest discover -s tests -p "test_*.py" -v
python -I -B tools/test_image.py -v
```

测试覆盖缺失 worker、单个元素位差、输出 token 变化、跨版本混用、缺轮及 1 ns 越界。测试使用脱敏记录与合成反例。

## 许可与用途

用于华为昇腾 AI 处理器的软件开发和实验验证。保留各文件原始声明及 [CANN Open Software License Agreement 2.0](LICENSE) 和 [Apache-2.0](LICENSE-Apache-2.0)。各文件按其适用的许可使用。第三方依赖和模型另行取得。
