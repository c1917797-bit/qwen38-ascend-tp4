# SPDX-License-Identifier: Apache-2.0
"""按槽号读取 FP32 状态，转成 BF16，禁用的中间一行须为零。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common.example import run
from common.op_cases import compare


def example(torch):
    from operators.gather_ssm_states.torch_binding import gather_ssm_states

    cache = torch.randn(4, 12, 128, 128, dtype=torch.float32, device="cpu")
    slots = torch.tensor([3, -1, 0], dtype=torch.int32, device="cpu")
    enabled = slots >= 0
    expected = torch.stack((cache[3], torch.zeros_like(cache[0]), cache[0])).bfloat16()

    state = cache.npu()
    dense = gather_ssm_states(state, slots.npu(), enabled.npu(), output_dtype=torch.bfloat16)
    # 同时验证缓存未被改动。
    compare(cache, state)
    return expected, dense


if __name__ == "__main__":
    run("gather_ssm_states", example)
