# SPDX-License-Identifier: Apache-2.0
"""Inference-only GDN graph input binding for up to 12 paired NPU tensors.

Call bind(src, dst) with the original copy order, excluding absent residuals.
True means all copies were queued on the current stream or empty. False means
no writes were queued and the caller must perform the original copy_ loop.
Mismatched list lengths or changed shape, dtype or device raise an exception.
Use only with ordinary dense-format NPU storage, outside graph capture.
"""
from pathlib import Path

import torch

torch.ops.load_library(str(Path(__file__).resolve().parents[1] / "q38bind.so"))
bind = torch.ops.q38v18.bind.default
