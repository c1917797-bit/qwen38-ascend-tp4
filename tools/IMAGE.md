# 为 TP4 实验准备正式镜像

[exact-image-python](exact-image-python) 是可单独安装的 Bash 包装器，供
[构建脚本](../build.sh) 生成的运行目录和 [实验入口](../runtime/vllm_ascend/execute-fast.py) 使用。
以下命令从本仓库根目录执行。使用有权使用的正式镜像，先在本地记录镜像摘要、
目标平台与驱动版本。仓库不提供镜像、权重、驱动或凭据。

## 版本与前提

| 项目 | 本实验使用的版本或路径 |
|---|---|
| 平台 | Linux aarch64，目标设备为 Ascend 910B4 |
| CANN | `/usr/local/Ascend/cann-9.2.1`，含 bisheng、ld.lld 和开发文件 |
| Python | `/usr/local/python3.12.16/bin/python3.12` |
| torch | `2.10.0+cpu`，配套 Ascend 扩展 |
| torch-npu | `2.10.0.post7` |
| vllm | 发行包元数据为 `0.30.0+empty`，`vllm.__version__` 为 `0.30.0` |
| vllm-ascend | `0.30.0` |

包装器依赖 Bash 和常规 Linux 工具。准备镜像时保留软链接、文件权限、Python
包及原始元数据。由宿主机和调度器提供兼容的 NPU 驱动、驱动动态库、设备节点
和访问权限。单独解包镜像不会获得设备访问权限。

## 准备独立目录

在仓库外新建一个由当前用户管理的目录。示例路径可替换，构建脚本需要不含空格的
绝对路径。不要覆盖已有实验的解释器或包装器。

```bash
export Q38_RUNTIME=/var/tmp/q38-image-01
mkdir -m 700 "$Q38_RUNTIME"
```

选择下列一种方式提供 `rootfs`。

**已有解包目录或只读挂载**。把 `IMAGE_ROOT` 设成应用完所有镜像层的完整文件系统根，
其下应能直接找到 `usr/local`。也可以由容器运行环境直接将这份根文件系统挂载到
`$Q38_RUNTIME/rootfs`，此时跳过链接命令。

```bash
export IMAGE_ROOT=/opt/images/vllm-ascend-0.30.0/rootfs
test -x "$IMAGE_ROOT/usr/local/python3.12.16/bin/python3.12"
ln -s -- "$IMAGE_ROOT" "$Q38_RUNTIME/rootfs"
```

**正在该正式镜像的容器内执行**。如果当前容器的 `/usr/local` 就是目标镜像内容，
可在该容器内让包装器看到同一套文件。只在该容器内使用以下命令。这个链接指向
容器根，归档、拷贝、查找或清理时避免递归跟随它。

```bash
test -x /usr/local/python3.12.16/bin/python3.12
test -x /usr/local/Ascend/cann-9.2.1/tools/bisheng_compiler/bin/bisheng
ln -s / "$Q38_RUNTIME/rootfs"
```

两种方式均在镜像外的独立目录安装包装器，并在不导入 Torch 的情况下预检。

```bash
install -m 755 tools/exact-image-python "$Q38_RUNTIME/exact-image-python"
"$Q38_RUNTIME/exact-image-python" --check-image
sha256sum "$Q38_RUNTIME/exact-image-python"
```

`--check-image` 验证平台、Python 版本、四个包的安装元数据、CANN 版本目录、
编译器和关键共享库的位置。它不会初始化 NPU。它无法证明镜像摘要、CANN 库内部版本、
驱动兼容性或模块在真实 worker 中的最终解析路径。构建仍需按 [BUILD.md](../BUILD.md)
提供 C++ 工具链、上游源码或已核验的设备对象以及独立的 `Q38_BUILD_ROOT`。

## 启动行为

常规调用原样转发 Python 参数和标准输入。包装器先用隔离模式预检，随后在同一进程
中启动镜像解释器。最终进程保留已有 `PYTHONPATH` 的顺序，实验脚本可将
`env_six` 或 `fastenv` 放在开头。原有驱动库搜索路径继续有效，镜像的 CANN、
Torch 和可选的 FLA 自定义算子路径按目录是否存在添加。调度器传入的
`ASCEND_VISIBLE_DEVICES`、`ASCEND_RT_VISIBLE_DEVICES`、HCCL 和 LCCL 设置原样保留。
不要在调用方的 `PYTHONPATH`、`LD_PRELOAD` 或当前目录放置另一套同名框架。
包装器不设置 `Q38_ENABLE`，也不申请或选择设备。

在调度器已允许使用设备的进程中，可以分别核对实际导入版本及 Python 路径。
仅在此步骤之后继续算子探针、四卡验证与计时。

```bash
"$Q38_RUNTIME/exact-image-python" -B - <<'PY'
import importlib.metadata as md
import sys
import torch, torch_npu, vllm, vllm_ascend
actual = (torch.__version__, torch_npu.__version__, vllm.__version__, md.version("vllm-ascend"))
if actual != ("2.10.0+cpu", "2.10.0.post7", "0.30.0", "0.30.0"):
    raise SystemExit(f"Unexpected runtime versions {actual}")
print(sys.executable, actual)
for module in (torch, torch_npu, vllm, vllm_ascend):
    print(module.__name__, module.__file__)
PY
```

若解包后的绝对软链接指向镜像外，或者宿主机缺少相容的系统库，优先使用原正式容器。
对于确需额外动态库的解包环境，可在 `$Q38_RUNTIME/native-libs` 中只放同一镜像
提供且已核验的依赖。不要混用另一版 CANN、替换宿主机驱动或将整套系统库加入搜索路径。

## CPU 自测与验证范围

```bash
bash -n tools/exact-image-python
python3 -B tools/test_image.py -v
```

测试使用标准库和模拟元数据，覆盖版本不符、重复发行包、错误链接、参数转发和环境保留。
本包装器已通过 CPU 自测和 910B4 解包镜像的版本、模块导入检查。设备映射、跨进程图回放及整模效果仍需在接收方环境复验。更换包装器后需重新生成与其摘要相符的预检记录。
