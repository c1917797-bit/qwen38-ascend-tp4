# SPDX-License-Identifier: Apache-2.0
"""CPU host-contract tests for gather_ssm_states. Run directly with Python."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common.contract_tests import StateTest, bf


class GatherContract(StateTest):
    def setUp(self):
        super().setUp()
        self.gather = self.state.gather_ssm_states
        self.flags = torch.ones(2, dtype=torch.bool)

    def test_ssm_conversion(self):
        result = self.gather(self.cache, self.ids, self.flags, output_dtype=torch.bfloat16)
        self.assertEqual(result.shape, (2, 12, 128, 128))
        self.assertEqual(result.dtype, torch.bfloat16)
        self.assertEqual(self.submit.call_args.args[1:], ([786432, 2, 786432, 393216, 3], 2, 32))

    def test_indices_and_flags(self):
        self.rejected(TypeError, self.gather, self.cache, self.ids.float(), self.flags)
        self.rejected(TypeError, self.gather, self.cache, self.ids[:, None], self.flags)
        self.rejected(ValueError, self.gather, self.cache, self.ids, self.flags[:1])
        self.rejected(ValueError, self.gather, self.cache, self.ids, self.flags.int())

    def test_conversion_and_row_alignment(self):
        self.rejected(TypeError, self.gather, torch.empty(3, 128), self.ids, self.flags,
                      output_dtype=torch.bfloat16)
        self.rejected(ValueError, self.gather, bf(3, 129), self.ids, self.flags)
        self.rejected(ValueError, self.gather, bf(3, 160)[:, 1:129], self.ids, self.flags)

    def test_empty_batch_is_a_noop(self):
        result = self.gather(self.cache, self.ids[:0], self.flags[:0])
        self.assertEqual(result.shape, (0, 12, 128, 128))
        self.submit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
