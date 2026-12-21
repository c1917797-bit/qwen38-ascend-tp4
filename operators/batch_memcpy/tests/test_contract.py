# SPDX-License-Identifier: Apache-2.0
"""CPU host-contract tests for batch_memcpy. Run directly with Python."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common.contract_tests import AdapterTest


class MemcpyContract(AdapterTest):
    def setUp(self):
        super().setUp()
        # Descriptors are never dereferenced by this CPU-only dispatcher.
        self.copy = self.adapter.Copy("b")
        self.reads = torch.zeros(2, dtype=torch.uint64)
        self.writes = torch.zeros_like(self.reads)
        self.counts = torch.tensor([15360, 786432], dtype=torch.int32)

    def test_dispatch(self):
        self.copy[(2,)](self.reads, self.writes, self.counts)
        self.assertEqual(self.submit.call_args.args[1:], ([2], 8, 32))

    def test_count_and_stride(self):
        for n in (0, 3):
            self.rejected(AssertionError, self.copy[(n,)], self.reads, self.writes, self.counts)
        self.rejected(AssertionError, self.copy[(2,)], self.reads, self.writes, self.counts[:1])
        self.rejected(AssertionError, self.copy[(2,)], self.reads, self.writes,
                      torch.zeros(4, dtype=torch.int32)[::2])

    def test_descriptor_dtypes(self):
        run = self.copy[(2,)]
        self.rejected(AssertionError, run, self.reads, self.writes, self.counts.long())
        self.rejected(AssertionError, run, self.reads, self.writes.long(), self.counts)
        self.rejected(AssertionError, run, self.counts, self.counts, self.counts)


if __name__ == "__main__":
    unittest.main()
