# SPDX-License-Identifier: Apache-2.0
"""Run one standalone example from a staged operator directory."""

import json
import os
from pathlib import Path
import sys

from common.op_cases import compare


def run(operator, example):
    runtime = Path(os.environ.get("OP_RUNTIME", Path.cwd())).resolve(strict=True)
    library = "norm30/q38_pair30.so" if operator == "add_rms_norm" else "q38v17.so"
    if not (runtime / library).is_file():
        raise FileNotFoundError(f"Build {operator} first. Missing {runtime / library}")
    sys.path.insert(0, str(runtime))
    import torch
    import torch_npu  # noqa: F401
    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

    torch.npu.set_device(0)
    torch.manual_seed(124)
    torch.use_deterministic_algorithms(True, warn_only=True)
    init_device_properties_triton()
    with torch.inference_mode():
        reference, actual = example(torch)
        stats = compare(reference, actual)
        outputs = actual if isinstance(actual, (tuple, list)) else (actual,)
        if any(t.device.type != "npu" for t in outputs):
            raise ValueError("the candidate must return NPU tensors")
        print(json.dumps({
            "operator": operator,
            "outputs": [{"shape": list(t.shape), "dtype": str(t.dtype)} for t in outputs],
            **stats,
        }, allow_nan=False))
