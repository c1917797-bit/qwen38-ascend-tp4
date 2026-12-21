# SPDX-License-Identifier: Apache-2.0
"""验证按十二个头展平的门控 RMSNorm，同时核对 FP32 逆均方根。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common.example import run


def example(torch):
    from operators.layer_norm_fwd.torch_binding import layer_norm_fwd_npu
    from vllm_ascend.ops.triton.layernorm_gated import layer_norm_fwd_npu as native

    rows = 32 * 12
    x = torch.randn(rows, 128, device="cpu").bfloat16().npu()
    z = torch.randn(rows, 128, device="cpu").bfloat16().npu()
    weight = torch.randn(128, device="cpu").bfloat16().npu()
    kwargs = dict(z=z, norm_before_gate=True, is_rms_norm=True)
    ref_y, ref_mean, ref_rstd = native(x, weight, None, 1e-6, **kwargs)
    y, mean, rstd = layer_norm_fwd_npu(x, weight, None, 1e-6, **kwargs)
    if ref_mean is not None or mean is not None:
        raise ValueError("unexpected mean in gated RMSNorm")
    return (ref_y, ref_rstd), (y, rstd)


if __name__ == "__main__":
    run("layer_norm_fwd", example)
