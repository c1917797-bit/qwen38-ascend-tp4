# SPDX-License-Identifier: Apache-2.0
"""CPU checks for host validation and dispatch metadata.

Use real PyTorch tensors and the shipped host adapters. Replace the extension
loader and dispatcher only. These tests never execute a device kernel.
"""
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[1]


def load_host(name, source):
    spec = importlib.util.spec_from_file_location(name, ROOT / source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bf(*shape):
    return torch.empty(shape, dtype=torch.bfloat16, device="cpu")


class AdapterTest(unittest.TestCase):
    def setUp(self):
        self.submit = Mock()
        ops = SimpleNamespace(submit=SimpleNamespace(default=self.submit))
        # Restore the original dispatcher immediately after loading the adapter.
        with patch.dict(vars(torch.ops), load_library=Mock(), q38v17=ops):
            self.adapter = load_host("_contract.adapter", "common/bridge/adapter.py")

    def rejected(self, exception, fn, *args, **kwargs):
        with self.assertRaises(exception):
            fn(*args, **kwargs)
        self.submit.assert_not_called()


class StateTest(AdapterTest):
    def setUp(self):
        super().setUp()
        with patch.dict(sys.modules, {"_contract.adapter": self.adapter}):
            self.state = load_host("_contract.state_adapter", "common/ssm/state_adapter.py")
        self.ids = torch.tensor([2, 0], dtype=torch.int32)
        self.cache = torch.empty(3, 12, 128, 128, dtype=torch.float32)
