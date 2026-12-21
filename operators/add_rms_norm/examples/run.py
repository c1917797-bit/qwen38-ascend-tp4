# SPDX-License-Identifier: Apache-2.0
"""验证 513 行输入的归一化输出和残差，最后一块只有一行。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common.example import run


def example(torch):
    from types import SimpleNamespace
    import vllm_ascend.vllm_ascend_C  # noqa: F401
    from vllm_ascend.utils import enable_custom_op
    from operators.add_rms_norm.torch_binding import Post5120

    if not enable_custom_op():
        raise RuntimeError("native vLLM-Ascend operators unavailable")
    a = torch.randn(513, 5120, device="cpu").bfloat16().npu()
    b = torch.randn(513, 5120, device="cpu").bfloat16().npu()
    weight = torch.randn(5120, device="cpu").bfloat16().npu()
    layer = SimpleNamespace(weight=weight, variance_epsilon=1e-6)

    expected_y, _, expected_residual = torch.ops._C_ascend.npu_add_rms_norm_bias(
        a, b, 1.0 + weight, None, layer.variance_epsilon,
    )
    # Gemma 模式下封装内部计算 gamma = 1 + weight，目标残差不能复用 b。
    norm = Post5120(mode=2, gemma=True)
    y, residual = norm(layer, a, b, dest=torch.empty_like(b))
    return (expected_y, expected_residual), (y, residual)


if __name__ == "__main__":
    run("add_rms_norm", example)
