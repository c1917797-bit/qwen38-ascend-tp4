# SPDX-License-Identifier: Apache-2.0
"""CPU host-contract tests for add_rms_norm. Run directly with Python."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common.contract_tests import bf, load_host

Post5120 = load_host("_contract.add", "operators/add_rms_norm/torch_binding/add5120.py").Post5120


class AddRMSContract(unittest.TestCase):
    def setUp(self):
        self.submit = Mock()
        self.add = Post5120(op=self.submit, device_type="cpu", gemma=False)
        self.layer = SimpleNamespace(variance_epsilon=1e-6, weight=bf(5120))
        self.x, self.residual, self.dest = (bf(513, 5120) for _ in range(3))

    @torch.inference_mode()
    def test_lower_bound_dispatch(self):
        y, dest = self.add(self.layer, self.x, self.residual, self.dest)
        self.assertEqual(y.shape, self.x.shape)
        self.assertIs(dest, self.dest)
        self.assertEqual(self.submit.call_args.args[-2:], (2, 1e-6))

    @torch.inference_mode()
    def test_shape_and_aliasing(self):
        with self.assertRaisesRegex(RuntimeError, "513"):
            self.add(self.layer, self.x[:512], self.residual[:512], self.dest[:512])
        with self.assertRaisesRegex(RuntimeError, "input alias"):
            self.add(self.layer, self.x, self.x, self.dest)
        with self.assertRaisesRegex(RuntimeError, "overlapping destination"):
            self.add(self.layer, self.x, self.residual, self.residual)
        self.submit.assert_not_called()

    @torch.inference_mode()
    def test_mode_bias_epsilon(self):
        with self.assertRaisesRegex(RuntimeError, "mode 2"):
            Post5120(mode=1, op=self.submit)
        self.layer.bias = bf(5120)
        with self.assertRaisesRegex(RuntimeError, "bias"):
            self.add(self.layer, self.x, self.residual, self.dest)
        self.layer.bias = None
        self.layer.variance_epsilon = float("nan")
        with self.assertRaisesRegex(RuntimeError, "epsilon"):
            self.add(self.layer, self.x, self.residual, self.dest)
        self.submit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
