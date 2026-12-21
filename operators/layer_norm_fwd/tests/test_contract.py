# SPDX-License-Identifier: Apache-2.0
"""CPU host-contract tests for layer_norm_fwd. Run directly with Python."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common.contract_tests import AdapterTest, bf


class GatedRMSContract(AdapterTest):
    def setUp(self):
        super().setUp()
        self.rms = self.adapter.layer_norm_fwd_npu
        self.inputs = dict(x=bf(12, 128), weight=bf(128), bias=None, eps=1e-6,
                           z=bf(12, 128), norm_before_gate=True, is_rms_norm=True)

    def test_gated_output(self):
        y, mean, rstd = self.rms(**self.inputs)
        self.assertEqual((tuple(y.shape), y.dtype), ((12, 128), torch.bfloat16))
        self.assertIsNone(mean)
        self.assertEqual((tuple(rstd.shape), rstd.dtype), ((12,), torch.float32))
        self.assertEqual(self.submit.call_args.args[2:], (1, 2))

    def test_reject_unsupported_modes(self):
        for field, value in (("bias", bf(128)), ("group_size", 64),
                             ("norm_before_gate", False), ("is_rms_norm", False),
                             ("z", None), ("out", bf(12, 128))):
            with self.subTest(field=field):
                self.rejected(AssertionError, self.rms, **dict(self.inputs, **{field: value}))

    def test_width_dtype_and_shape(self):
        self.rejected(AssertionError, self.rms, **dict(self.inputs, weight=bf(127)))
        self.rejected(AssertionError, self.rms, **dict(self.inputs, x=bf(12, 128).float()))
        self.rejected(AssertionError, self.rms, **dict(self.inputs, z=bf(11, 128)))


if __name__ == "__main__":
    unittest.main()
