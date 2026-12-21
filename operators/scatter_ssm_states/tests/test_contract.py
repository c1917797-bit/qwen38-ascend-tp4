# SPDX-License-Identifier: Apache-2.0
"""CPU host-contract tests for scatter_ssm_states. Run directly with Python."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common.contract_tests import StateTest, bf


class ScatterContract(StateTest):
    def setUp(self):
        super().setUp()
        self.scatter = self.state.scatter_ssm_states_
        self.dense = bf(2, 12, 128, 128)

    def test_ssm_conversion(self):
        self.assertIsNone(self.scatter(self.cache, self.ids, self.dense))
        self.assertEqual(self.submit.call_args.args[1:], ([786432, 2, 393216, 786432, 4], 2, 32))

    def test_slot_vector_and_source(self):
        self.rejected(TypeError, self.scatter, self.cache, self.ids.float(), self.dense)
        self.rejected(TypeError, self.scatter, self.cache, self.ids[:, None], self.dense)
        self.rejected(ValueError, self.scatter, self.cache, self.ids, self.dense[:1])
        self.rejected(ValueError, self.scatter, self.cache, self.ids, self.dense[:, :11])
        self.rejected(TypeError, self.scatter, torch.empty(3, 128), self.ids, bf(2, 128))

    def test_layout(self):
        self.rejected(ValueError, self.scatter, self.cache, self.ids, self.dense.transpose(-1, -2))
        self.rejected(ValueError, self.scatter, bf(3, 129), self.ids, bf(2, 129))
        self.rejected(ValueError, self.scatter, bf(3, 128), self.ids, bf(2, 160)[:, 1:129])

    def test_empty_batch_is_a_noop(self):
        self.scatter(self.cache, self.ids[:0], self.dense[:0])
        self.submit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
