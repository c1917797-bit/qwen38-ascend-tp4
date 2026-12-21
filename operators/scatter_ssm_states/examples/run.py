# SPDX-License-Identifier: Apache-2.0
"""按唯一槽号原地写回两行 BF16 状态，并核对未选中的 FP32 缓存。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common.example import run
from common.op_cases import compare


def example(torch):
    from operators.scatter_ssm_states.torch_binding import scatter_ssm_states_

    cache = torch.randn(4, 12, 128, 128, dtype=torch.float32, device="cpu")
    dense = torch.randn(2, 12, 128, 128, device="cpu").bfloat16()
    slots = torch.tensor([3, 0], dtype=torch.int32, device="cpu")
    expected = cache.clone()
    expected[slots.long()] = dense.float()

    state, source = cache.npu(), dense.npu()
    scatter_ssm_states_(state, slots.npu(), source)
    # 校验整个缓存及源缓冲区，可发现误写相邻槽的情况。
    compare(dense, source)
    return expected, state


if __name__ == "__main__":
    run("scatter_ssm_states", example)
