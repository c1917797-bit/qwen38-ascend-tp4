# 独立算子的构建与测量

每次选择一个目录，在一个新进程中加载该算子的共享库。执行流程见各算子的 [README](../../README.md#单算子验证)。所有路径相对仓库根。需要 Python 3.11 或 3.12 运行离线检查，设备执行使用 [0.30.0 正式镜像](../../tools/IMAGE.md) 中的 CPython 3.12.16。

## 构建边界

- `operators/<name>/op_host/targets.sh` 声明需要的源码、生成的对象和桥。所有构建使用同一份 [CANN 9.2.1 工具链参数](../../scripts/toolchain.sh)。只校验所选算子的依赖。每个构建目录都有独立的 `runtime/`、中间文件和 `artifacts.sha256`。启动前会复核设备对象、动态库和适配器。
- [共享桥](../../common/bridge/)运行时只加载本算子选择的向量核。两个状态算子在各自目录有编译入口，共用[行搬运实现](../../common/ssm/)，方向和转换由主机传参。L2Norm 的通用长度复用[分块归约](../../operators/layer_norm_fwd/op_kernel/norm_tiled.cpp)。AddRMSNorm 有独立桥。每个算子均可单独构建，无需先构建其余算子。
- 主机推理接口通过 `torch_binding` 导出。按样例使用同一逻辑 NPU、合法的形状与步长，保留输入到异步任务结束。底层 `submit`、裸指针和未经核对的槽号仅用于内部派发。不要加 `-O`，主机检查依赖 Python 断言。不要在同一进程加载多个独立构建中注册同名 Torch 库的桥。
- 构建与结果使用不同的外部目录。清单固定本版受测源码，修改源码需重新审核对应摘要并生成新证据。整模的历史证据另外核对其源码摘要，改动受测实现后不能沿用旧成绩。

## 逐步执行

```bash
export Q38_RUNTIME=/var/tmp/q38-image-01
work=$(mktemp -d /var/tmp/q38-test-XXXXXXXX)
export OP_BUILD_ROOT=$work/build OP_RESULTS=$work/results
name=gather_ssm_states
op=operators/$name
bash "$op/build.sh" --check
bash "$op/build.sh"
# 以下设备命令由调度器提供逻辑设备 0
bash "$op/run.sh" example
bash "$op/run.sh" accuracy
bash "$op/run.sh" benchmark
bash "$op/run.sh" profile
python3 -I -B common/report.py "$OP_RESULTS" --operator "$name" \
    --out "$work/result.json" --markdown "$work/result.md"
```

一次性执行时可用 `all` 代替最后三个设备测试。共享机器可先用 `measure` 完成精度、计时、采集，释放设备后在同一环境用 `export` 解析。两种方式均保留原始采样。发生导出错误时查阅 `$OP_RESULTS/$name/msprof/export.log`，解决环境问题后可对已有 `capture.json` 和原始目录执行 `export`。已生成的结果文件禁止覆盖。用 `common/report.py` 汇总多个目录时，同一算子每种结果只能有一个来源。对单项验证指定 `--operator`，未指定时仅汇总找到的算子。

也可使用 CMake 选择一个算子。Linux 上使用 CMake 3.18 及以上。以下示例与上面独立，使用新的外部构建目录。

```bash
b=$(mktemp -d /var/tmp/q38-cmake-XXXXXXXX)
cmake -S operators/gather_ssm_states -B "$b"
cmake --build "$b" --target check_sources
cmake --build "$b"
cmake --build "$b" --target example
cmake --build "$b" --target measure
cmake --build "$b" --target export
python3 -I -B common/report.py "$b/results" --operator gather_ssm_states --out "$b/report.json"
```

## 如何读精度和时延

1. **精度**。以固定种子创建输入，比较正式版原生实现和候选的输出元数据及逐字节内容，含有符号零。状态读写和批量拷贝还核对保护区与未写位置。原生实现需在镜像内可用。脚本会检查 Triton 对照文件的 SHA-256。各算子额外校验范围见 `reference/cases.py`。计时和采样前后均复核对应输出。任一位不同即失败。各用例的 `elements` 包括用例选取的整块输出或状态，不能直接当作模型 token 数或有效拷贝字节数。
2. **整次调用**。原生和候选交替先行，共 8 对。每臂每轮预热 4 次并同步，调用 32 次再同步一次。记录主机提交用时及含末次同步的批量用时，两者均除以 32。表中取 8 轮的中位数，单位 µs。时延降幅为 `(1 - 候选中位数 / 原生中位数) × 100%`。下降轮数按同轮配对计算。共享主机并发、队列及分配器都会影响这一口径。
3. **设备任务**。在计时区外通过 CANN Profiler API 采集任务时间和 PipeUtilization。独立的 Ceil 标记隔开每个调用，采样每形状每臂 12 次，标记从统计中剔除。解析器校验窗口数量和目标内核。用镜像内的 msprof 导出 `op_summary`，必要时读 `task_time`。主核时间只加总匹配的内核，设备总和还含查表、整理、转换等辅助任务。并行任务可能重叠，两者均不能直接当作请求时延。VEC、MTE2、MTE3 分别反映向量计算、读入和写回流水线的占用比例。不同流水线可重叠，比例不要求相加为 100%。缺失项保留为空。
4. **整模**。使用独立的 [TP4 验收](../../README.md#在自己的-910-上重跑)，指标为同批等量输出的吞吐提升 `对照用时 / 候选用时 - 1`。算子时延降幅不能与整模吞吐提升直接相加。门控融合、图回放和跨层调度会改变实际调用次数。

原始 Profiler 目录、地址和运行日志仅保留在本地。公开摘要保留各轮时延、测试与运行时指纹、采样文件摘要、设备统计和位差计数。
