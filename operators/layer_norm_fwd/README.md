# 门控 RMSNorm

BF16 激活和门控 `[12T,128]`、权重 `[128]`。仅支持先 RMSNorm 后门控，输出含 FP32 逆均方根。

原生对照为 `_layer_norm_fwd_1pass_kernel_npu`，候选通过 [PyTorch 入口](torch_binding/__init__.py) 的 `layer_norm_fwd_npu` 调用 [Ascend C 实现](op_kernel/)。对应设备入口为 `q38_norm`。按行分块，将平方归约、缩放、权重和 SiLU 门控串联。

- [历史单算子优化报告](reports/README.md) · [PDF](reports/optimization.pdf)
- [接口、分块策略和精度边界](DESIGN.md)
- [独立编译目标及依赖](op_host/targets.sh) · [完整调用示例](examples/run.py)
- [接口测试](tests/test_contract.py) · [原生参考和对照用例](reference/cases.py)
- [910B4 性能与 msprof 分析](profiling/README.md)

## 单算子复现

在仓库根执行。准备 [正式镜像](../../tools/IMAGE.md)，由调度器映射一张 910B4 至逻辑设备 0。构建和测试都不需要模型权重。使用独立进程加载当前算子的桥，保留构建目录原址。

```bash
op=operators/layer_norm_fwd
export Q38_RUNTIME=/var/tmp/q38-image-01
work=$(mktemp -d /var/tmp/q38-op-XXXXXXXX)
export OP_BUILD_ROOT=$work/build OP_RESULTS=$work/results
bash "$op/build.sh" --check
bash "$op/build.sh"
bash "$op/run.sh" example
bash "$op/run.sh" all
python3 -I -B common/report.py "$OP_RESULTS" --operator layer_norm_fwd \
  --out "$work/result.json" --markdown "$work/result.md"
```

若分开执行，依次使用 `run.sh accuracy`、`run.sh benchmark`、`run.sh profile`，跳过 `run.sh all`。结果写入 `$OP_RESULTS/layer_norm_fwd/`，重复试验时换新结果根。任何逐位差异、缺少采样窗口或参考版本错误都会中断对应验证。

CPU 安装 PyTorch 后可单独运行 `python3 -B "$op/tests/test_contract.py"`。该测试拦截底层提交，只检查参数与派发。设备精度和计时要求在正式镜像执行。详见[测试方法](../../benchmarks/operator/README.md)。
