# stable30 的 Ascend C 内核和 PyTorch 桥

本目录保存 Qwen3.8-27B BF16、TP4、910B4 的实验源码。目标环境为 vLLM 和
vLLM-Ascend 0.30.0 正式镜像内的 CANN 9.2.1。构建不会加载模型、启动推理、
安装全局 OPP 或修改镜像。桥接库只在实验进程显式加载后生效。

单独开发或测试一个算子可从[算子索引](README.md#单算子验证)进入。该方式按目标选取编译单元，默认无需预填充的上游代码、模型权重或 TP4。以下流程面向整模。

## 来源与边界

源码按算子归档，表中目录名指构建后的相对路径。[路径表](common/layout.json)把逻辑文件映射到仓内源码，[构建清单](common/model.sha256)锁定完整的 89 个文件。构建先在临时目录逐个核对 SHA-256并复制，再执行[模型编译脚本](scripts/compile_model.sh)。这样可保持验证程序的相对导入、设备对象名称和历史记录中的文件标识。

| 目录 | 来源、用途与构建产物 |
|---|---|
| [ascend](common/bridge/) | 13 个 C++ 文件在 v20 至 v23 的留档中逐字相同。五个 Python 适配器取自 v30。共生成 11 个向量核对象，含 `norm_tiled.cpp → obj/norm.o`、`state_v2.cpp → obj/state.o`。十个入口由 `q38v17.so` 分发，图输入绑定单独使用 `q38bind.so` 和 `obj/bind.o`。 |
| [fix](operators/split_qkv_rmsnorm_mrope/) | v13 至 v17 留档中相同的预填充 QKV 源码与桥。非整批尾段也使用这条路径。`q38fix.so` 内嵌七块 QKV 对象。整批宽度的解码前缀另走 `ascend/qkv.cpp`。 |
| [stage_norm](operators/add_rms_norm/variants/stage_norm/) | v22 D 对照的单行 AddRMSNorm，注册为 `q38add5120`。 |
| [norm23](operators/add_rms_norm/variants/norm23/) 与 [n40](operators/add_rms_norm/variants/n40/) | 两个版本共享同一份双行设备映像，各自编译主机桥。`q38wide5120` 对 1280、2560 行调度 40 个向量核，常规路径使用 `q38ahead5120`。 |
| [norm30](operators/add_rms_norm/) | `q38pair30` 将残差与归一化输出分开，延迟对应搬运等待。stable30 只在 5248 行、模式 2 选用它，短行及其他长度仍按原策略调度。 |

[源码清单](common/model-sources.sha256)覆盖 34 个内核、桥、适配器和测试文件。33 个文件
逐字保留。仅给 `fix/launch.cpp` 去掉了文件末尾多余的一个换行字节，原文件 SHA-256
为 `1c1c4f75d6eaac570325a5a0cf544e30a47bd0b2725dc78303390d42d5ec7ba6`。
v30 四组确认记录中，11 个公共设备对象及三个公共桥的摘要与 v20 至 v23 的记录相同。
这是恢复历史源码的依据。新路径、工具链和链接选项可能改变产物摘要，须独立检查新构建。
910B4 的四组实测使用固定设备对象作为构建输入。独立源码构建从公开上游固定提交生成了相同 SHA-256 的七块对象。

## 本地预检

从本项目目录运行。第一条仅检查源码摘要和脚本，第二条需要 CPU PyTorch。

```bash
bash build.sh --check
python3 -B operators/add_rms_norm/tests/test_contract.py -v
```

配置下述任一 QKV 来源后，再运行一次 `bash build.sh --check`。本地源码模式会从
Git 对象库读取固定提交，在内存中验证主机补丁和头文件。对象模式会校验完整 SHA-256。
预检不写入源码树。可通过 `Q38_PYTHON` 指定构建辅助程序所用的本地 Python 3。

## 构建

使用 Linux aarch64、Bash、Git、GNU coreutils、tar、CMake、支持 C++17 的 g++ 和
binutils。镜像解包根下需有 `rootfs/usr/local/Ascend/cann-9.2.1`、
`rootfs/usr/local/python3.12.16`，包含 bisheng、ld.lld、Torch 与 torch_npu 开发文件。
主机桥使用 `_GLIBCXX_USE_CXX11_ABI=1`。用完整 Git 工作树运行，构建只按清单复制经过校验的
项目代码和许可文件。以下路径为示例，请使用本机绝对路径，避免空格和特殊字符。

```bash
export Q38_RUNTIME=/opt/images/vllm-ascend-0.30.0
export Q38_BUILD_ROOT=/var/tmp/q38-stable30-build-01
export Q38_OPS_SOURCE=/opt/src/ops-transformer
bash build.sh --check
bash reproduce.sh build
cd "$Q38_BUILD_ROOT/runtime"
sha256sum --strict -c ../artifacts.sha256
```

构建目录须在仓库和镜像外，父目录已存在，末级目录全新。源码模式使用
[cann/ops-transformer 的固定版本](https://gitcode.com/cann/ops-transformer/tree/db36b2181ed0a6d11096d94adf8709572035e81c)
作为重建基底。准备好完整本地对象库和上游所需依赖，离线构建可用 `Q38_OPS_DEPS`
指定本地第三方依赖目录。脚本将依赖复制到独立目录并传递 `--cann_3rd_lib_path`。
上游构建所需的依赖和工具不随本项目分发。受限环境应在禁网构建环境中使用完整依赖。
源码方式须准备第三方依赖，实际使用的对象始终由完整 SHA-256 验收。

[主机补丁](operators/split_qkv_rmsnorm_mrope/op_host/qkv_opp.py)在临时导出中复用 v12 的 6Q/1KV 形状和 tiling 条件，
直接放入最终的 `split_qkv_rmsnorm_mrope.cpp`。按
`--pkg --experimental --soc=ascend910b --ops=split_qkv_rmsnorm_mrope`
构建，OPP 只解包到构建根。只有七块对象 SHA-256 为
`f8ebef9264c2c4b27e769503260f5d25fbd9c8632e50dd5a582371661cb865ae`
时才嵌入桥接库。若有合规保留的原始对象，可用下列方式替代上游源码构建，其余内核
及所有桥仍从源码重建。摘要不符时停止，保留失败记录并核对版本及构建工具。

```bash
unset Q38_OPS_SOURCE
export Q38_QKV_OBJECT=/opt/local-objects/SplitQkvRmsnormMrope_564701d84b8b3c8e7ef0f63c6111b9ab.o
export Q38_BUILD_ROOT=/var/tmp/q38-stable30-build-02
bash build.sh --check
bash reproduce.sh build
```

## 验证与回退

构建成功后，`$Q38_BUILD_ROOT/runtime` 是运行根目录。保留这个位置，部分桥内嵌对象
目录和依赖库的绝对路径。核对 `artifacts.sha256` 中 15 个外部设备对象和 7 个桥，
在新进程内按模型测试约定加载。构建不要求设备配额。运行以下探针之前应取得调度许可，
进入同一正式镜像的 Python 环境，并将示例中的逻辑设备索引替换为已获授权的索引。

```bash
cd "$Q38_BUILD_ROOT/runtime"
"$Q38_RUNTIME/exact-image-python" -B norm30/probe30.py 0 --rows 539 1280 2560 5248 8064 --output-dir results/probe30
```

探针首次与末次检查均要求归一化结果、残差、保护区和三个输入的错误数为零。它用
预分配输出和缓存的 gamma 交替测量新旧调用，时间包含主机提交与同步。CPU 测试
不能确认设备舍入与跨流水线事件的执行顺序。探针结果也不能证明整模加速。
整模使用前需核对四个 rank 的实际调用、完整张量与状态逐位一致、生成 token 一致。
任一不符就停用该构建，退出实验进程，以未注入实验模块的原镜像重新启动并核对恢复情况。

## 许可

保留所有源文件的原始文件头。[CANN Open Software License Agreement 2.0](LICENSE)
对应标明该许可的 QKV、GDN Gating、融合和状态搬运代码，其中包括来自
`experimental/attention` 的 `split_qkv_rmsnorm_mrope`、`fused_gdn_gating`
与 `group_memcpy` 相关实现。带 `SPDX-License-Identifier: Apache-2.0`
的文件保留其 [Apache 2.0 许可](LICENSE-Apache-2.0)。历史未标注许可的文件
未重新授权。再分发前需单独核对其来源和权限。镜像、权重、第三方依赖和编译产物均
不随源码提供。
