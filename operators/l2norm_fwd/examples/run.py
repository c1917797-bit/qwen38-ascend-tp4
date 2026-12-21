# SPDX-License-Identifier: Apache-2.0
"""验证 BS32、四个头、每头 128 维的 L2 归一化。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common.example import run


def example(torch):
    from operators.l2norm_fwd.torch_binding import l2_special
    from vllm.third_party.flash_linear_attention.ops import l2norm

    if l2norm.USE_DEFAULT_FLA_NORM:
        raise RuntimeError("Set USE_DEFAULT_FLA_NORM=0 before starting Python")
    x = torch.randn(1, 32, 4, 128, device="cpu").bfloat16().npu()
    expected = l2norm.l2norm_fwd(x, eps=1e-6)
    y = l2_special(x, variant="a")
    return expected, y


if __name__ == "__main__":
    run("l2norm_fwd", example)
