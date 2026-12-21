# SPDX-License-Identifier: Apache-2.0
"""CPU host-contract tests for fused_gdn_gating. Run directly with Python."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common.contract_tests import AdapterTest, bf


class GatingContract(AdapterTest):
    def setUp(self):
        super().setUp()
        self.gate = self.adapter.fused_gdn_gating_patch
        self.args = (torch.zeros(12), bf(32, 12), bf(32, 12), bf(12))

    def test_gate_layout(self):
        g, beta = self.gate(*self.args)
        self.assertEqual(g.shape, (1, 32, 12))
        self.assertEqual(beta.shape, g.shape)
        self.assertEqual((g.dtype, beta.dtype), (torch.float32, torch.bfloat16))
        self.assertEqual(self.submit.call_args.args[1:], ([32, 0], 3, 8))

    def test_input_restrictions(self):
        for index, value in ((0, torch.zeros(11)), (1, bf(32, 11)),
                             (2, bf(31, 12)), (2, bf(32, 12).float()),
                             (3, bf(13)), (3, torch.ones(12, dtype=torch.int32))):
            with self.subTest(index=index, shape=value.shape, dtype=value.dtype):
                args = list(self.args)
                args[index] = value
                self.rejected(AssertionError, self.gate, *args)
        self.rejected(AssertionError, self.gate, torch.zeros(12), bf(0, 12), bf(0, 12), bf(12))

    def test_unsupported_softplus(self):
        self.rejected(AssertionError, self.gate, *self.args, beta=2.0)
        self.rejected(AssertionError, self.gate, *self.args, threshold=10.0)


if __name__ == "__main__":
    unittest.main()
