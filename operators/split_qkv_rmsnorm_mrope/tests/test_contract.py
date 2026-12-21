# SPDX-License-Identifier: Apache-2.0
"""CPU host-contract tests for split_qkv_rmsnorm_mrope. Run directly with Python."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common.contract_tests import AdapterTest, bf


class QKVContract(AdapterTest):
    def setUp(self):
        super().setUp()
        self.args = (bf(1, 3584), bf(256), bf(256), bf(16, 64),
                     torch.zeros(3, 1, dtype=torch.int64))

    def test_decode_layout(self):
        outputs = self.adapter.qkv(*self.args)
        self.assertEqual([tuple(x.shape) for x in outputs],
                         [(1, 1536), (1, 256), (1, 256), (1, 1536)])
        self.assertEqual(self.submit.call_args.args[1:], ([1, 16, 1], 0, 7))

    def test_invalid_inputs(self):
        for index, value in ((0, bf(1, 3583)), (0, bf(1, 3584).float()),
                             (1, bf(255)), (3, bf(16, 32)),
                             (4, torch.zeros(3, 1, dtype=torch.int32)),
                             (4, torch.zeros(3, 2, dtype=torch.int64)[:, :1])):
            with self.subTest(index=index, shape=value.shape, dtype=value.dtype):
                args = list(self.args)
                args[index] = value
                self.rejected(AssertionError, self.adapter.qkv, *args)

    def test_unsupported_batch(self):
        self.rejected(AssertionError, self.adapter.qkv, bf(2, 3584), *self.args[1:4],
                      torch.zeros(3, 2, dtype=torch.int64))


if __name__ == "__main__":
    unittest.main()
