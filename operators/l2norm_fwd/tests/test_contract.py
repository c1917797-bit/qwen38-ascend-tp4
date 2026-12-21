# SPDX-License-Identifier: Apache-2.0
"""CPU host-contract tests for l2norm_fwd. Run directly with Python."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common.contract_tests import AdapterTest, bf


class L2Contract(AdapterTest):
    def test_fast_dispatch(self):
        for tokens, variant, slot, blocks in ((1, "b", 6, 4), (32, "a", 5, 8)):
            x = bf(1, tokens, 4, 128)
            y = self.adapter.l2_special(x, variant)
            self.assertEqual(x.shape, y.shape)
            self.assertEqual(self.submit.call_args.args[1:], ([tokens], slot, blocks))

    def test_fast_path_restrictions(self):
        for x in (bf(1, 2, 4, 128), bf(1, 1, 3, 128), bf(1, 1, 4, 127),
                  bf(1, 1, 4, 128).float(), bf(1, 4, 128)):
            with self.subTest(shape=x.shape, dtype=x.dtype):
                self.rejected(AssertionError, self.adapter.l2_special, x, "b")
        self.rejected(AssertionError, self.adapter.l2_special, bf(1, 1, 4, 128), "x")

    def test_tiled_path_restrictions(self):
        self.rejected(AssertionError, self.adapter.l2norm_fwd, bf(1, 31, 4, 129))
        self.rejected(AssertionError, self.adapter.l2norm_fwd, bf(1, 31, 4, 128),
                      output_dtype=torch.float32)


if __name__ == "__main__":
    unittest.main()
