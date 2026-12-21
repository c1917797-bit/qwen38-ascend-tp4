# SPDX-License-Identifier: Apache-2.0
"""验证单 token 解码时六个 Q 头、一个 KV 头和门控的输出。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common.example import run


def example(torch):
    from operators.split_qkv_rmsnorm_mrope.torch_binding import qkv
    from vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope import (
        triton_split_qkv_rmsnorm_mrope,  # noqa: F401  注册原生算子
    )

    x = torch.randn(1, 3584, device="cpu").bfloat16().npu()
    wq = torch.ones(256, dtype=torch.bfloat16, device="cpu").npu()
    wk = wq.clone()
    angles = torch.randn(128, 32, device="cpu")
    cache = torch.cat((angles.cos(), angles.sin()), dim=1).bfloat16().npu()
    positions = torch.tensor([[2], [4], [6]], dtype=torch.int64, device="cpu").npu()

    expected = torch.ops.vllm.triton_split_qkv_rmsnorm_mrope(
        x, wq, wk, cache[positions], 6, 1, 256, 1e-6,
        [11, 11, 10], True, 64, None, None, True,
    )
    q, k, v, gate = qkv(x, wq, wk, cache, positions)
    return expected, (q, k, v, gate)


if __name__ == "__main__":
    run("split_qkv_rmsnorm_mrope", example)
