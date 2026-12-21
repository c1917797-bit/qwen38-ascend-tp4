# SPDX-License-Identifier: Apache-2.0
"""验证 32 个 token 的 FP32 衰减系数和 BF16 更新门。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common.example import run


def example(torch):
    from operators.fused_gdn_gating.torch_binding import fused_gdn_gating_patch
    from vllm_ascend.ops.triton.fused_gdn_gating import fused_gdn_gating_patch as native

    a_log = torch.randn(12, dtype=torch.float32, device="cpu") * 0.25
    a = torch.randn(32, 12, device="cpu").bfloat16().npu()
    b = torch.randn(32, 12, device="cpu").bfloat16().npu()
    bias = torch.randn(12, device="cpu").bfloat16().npu()
    args = (a_log.npu(), a, b, bias)
    expected = native(*args)
    g, beta = fused_gdn_gating_patch(*args)
    return expected, (g, beta)


if __name__ == "__main__":
    run("fused_gdn_gating", example)
