# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the v30 long-tile mode 2. No device performance claims."""
from pathlib import Path
import re
import unittest

import torch
from types import SimpleNamespace
if __package__:
    from .add5120 import Post5120
    from .probe30 import different
else:
    from add5120 import Post5120
    from probe30 import different

W = 5120
EPS = 1e-6
BF = torch.bfloat16


def assigned(n, block, blocks):
    for first in range(block * 2, n, blocks * 2):
        yield (first, min(n - first, 2))


def reference(a, b, weight):
    # v22 mode 2. Keep the 80 additions in a loop to reproduce the lane order.
    x = a.float() + b.float()
    sq = (x * x) * (1.0 / W)
    sums = torch.zeros((len(a), 64))
    for k in range(80):
        sums.add_(sq[:, k*64:(k+1)*64])
    norm = sums.sum(-1, keepdim=True)
    mid = x * (torch.ones_like(norm) / torch.sqrt(norm + EPS))
    return (mid.bfloat16().float() * weight.float()).bfloat16(), x.bfloat16()


def pair_schedule(a, b, weight):
    n = len(a)
    out = torch.full((2, n + 2, W), 9, dtype=BF)
    blocks = 40 if n in (1280, 2560) else 32
    groups = [[], []]
    for core in range(blocks):
        for first, count in assigned(n, core, blocks):
            groups[count - 1].append(first)
    for count, firsts in enumerate(groups, 1):
        if not firsts:
            continue
        # Run equal-sized tile groups together, using the core mapping.
        indices = torch.tensor(firsts)[:, None] + torch.arange(count)[None, :]
        xf = a[indices].float() + b[indices].float()
        packed = xf.bfloat16()
        out[1, 1 + indices] = packed
        zf = ((xf * xf) * (1.0 / W)).view(len(firsts), count, 80, 64)
        acc = torch.zeros((len(firsts), count, 64))
        for row in range(count):
            for lane_group in zf[:, row].unbind(1):
                acc[:, row].add_(lane_group)
        # Both CPU models use the same host final reduction tree. Its actual
        # device counterpart and all cross-pipe hazards require NPU testing.
        mean = acc.sum(-1)
        inv = torch.ones_like(mean) / torch.sqrt(mean + EPS)
        expanded = inv.repeat_interleave(8, dim=1)
        for row in range(count):
            xf[:, row].mul_(expanded[:, 8*row:8*row+1])
        buf = xf.bfloat16()
        xf.copy_(buf)
        for row in range(count):
            xf[:, row].mul_(weight.float())
        buf.copy_(xf)
        out[0, 1 + indices] = buf
    if not (out[:, (0, n+1)] == 9).all():
        raise AssertionError("guard overwritten")
    return out[0, 1:-1], out[1, 1:-1]


class Norm30(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_partition_and_prefetch(self):
        for rows in range(513, 8065):
            blocks = 40 if rows in (1280, 2560) else 32
            tiles = (rows + 1) // 2
            # Tile j has unique owner j % blocks and step j // blocks.
            seen = 0
            for b in range(blocks):
                count = len(range(b, tiles, blocks))
                self.assertEqual(len(range(2*b, rows, 2*blocks)), count)
                if count:
                    final = 2*b + 2*blocks*(count - 1)
                    self.assertLess(final, rows)
                    self.assertGreaterEqual(final + 2*blocks, rows)
                    seen += (count-1)*2 + min(2, rows - final)
            self.assertEqual(seen, rows)

    @torch.inference_mode()
    def test_rows_and_bytes(self):
        gen = torch.Generator().manual_seed(22023)
        def sample(*shape):
            return torch.randn(*shape, generator=gen).bfloat16()
        for n in (513, 539, 1152, 1280, 1408, 1793, 2560, 2816):
            a, b = sample(n, W), sample(n, W)
            g = (1.0 + sample(W) / 8).bfloat16()
            if n >= 3:
                b[0] = -a[0]
                b[1].mul_(64)
                b[2].mul_(1 / 256)
            expected = reference(a,b,g)
            actual = pair_schedule(a,b,g)
            for x,y in zip(actual,expected):
                self.assertTrue(torch.equal(x.view(torch.uint8),y.view(torch.uint8)), n)

    def test_abi_and_storage(self):
        source = Path(__file__).with_name('q38_pair30.cpp').read_text(encoding="utf-8")
        code = ' '.join(source.split())
        self.assertIn('void q38_pair30( GM_ADDR a, GM_ADDR b, GM_ADDR gamma, GM_ADDR y, '
                      'GM_ADDR residual, uint64_t rows, uint64_t mode, float eps)',code)
        self.assertIn('Mul(x[Width], x[Width], scale[8], Vec, Reps, rowScale)',code)
        self.assertIn('Add(sum[Vec], z[Width], sum[Vec], Vec, Reps, fold)',code)
        self.assertIn('185600',code)
        self.assertIn('auto packed = av[2 * Tile]', code)
        self.assertIn('auto out = av[3 * Tile]', code)
        self.assertEqual(4*W*2*2+(2*2*W+W+5*64)*4,185600)
        self.assertLess(185600,192*1024)
        self.assertLess(code.index('DataCopy(rg[offset]'),code.index('WholeReduceSum('))
        self.assertEqual(len(re.findall('DataCopy[(]yg', code)), 1)


    def test_event_pairing(self):
        src = Path(__file__).with_name('q38_pair30.cpp').read_text(encoding="utf-8")
        prologue, body = src.split("for (uint64_t row = first;")
        # A two-way handshake for every buffer. Expand actual SetFlag/WaitFlag
        # statements for one and many iterations and require balanced events.
        expr = re.compile(r"(Set|Wait)Flag<HardEvent::(\w+)>\(EVENT_ID([01])\)")
        self.assertEqual(len(expr.findall(src)), 18)
        for tiles in (1, 2, 3, 126):
            flags = set()
            def apply(line):
                hit = expr.search(line)
                if not hit:
                    return
                what, pipe, idx = hit.groups()
                token = pipe, idx
                if what == 'Set':
                    self.assertNotIn(token, flags)
                    flags.add(token)
                else:
                    self.assertIn(token, flags)
                    flags.remove(token)
            for line in prologue.splitlines():
                apply(line)
            for tile in range(tiles):
                skip = False
                for line in body.splitlines():
                    if line.strip() == "}":
                        skip = False
                    if tile + 1 == tiles and "if (next < rows)" in line:
                        skip = "{" in line
                        continue
                    if skip or (tile == 0 and "if (row != first)" in line):
                        continue
                    apply(line)
            self.assertFalse(flags)

    @torch.inference_mode()
    def test_wrapper(self):
        layer = SimpleNamespace(variance_epsilon=EPS, weight=torch.zeros(W, dtype=BF))
        a = torch.ones((513, W), dtype=BF)
        b = torch.zeros_like(a)
        dest = torch.full_like(a, -11)
        def fake(x, r, gamma, y, out, mode, eps):
            self.assertEqual((mode, eps), (2, EPS))
            self.assertTrue((gamma == 1).all())
            self.assertNotEqual(y.data_ptr(), out.data_ptr())
            y.copy_(x)
            out.copy_(r)
        op = Post5120("2", op=fake, device_type="cpu")
        y, updated = op(layer, a, b, dest)
        self.assertIs(updated, dest)
        self.assertTrue(torch.equal(y, a))
        self.assertTrue(torch.equal(updated, b))
        for mode in (0, 3, "v2", 2.0, False):
            with self.assertRaises(RuntimeError):
                Post5120(mode, op=fake, device_type="cpu")
        for args in [(a[:512], b[:512], dest[:512]), (a, a, dest),
                     (a, b, a), (a, b, b), (a.float(), b, dest)]:
            with self.assertRaises(RuntimeError):
                op(layer, *args)
        layer.bias_loaded = True
        with self.assertRaises(RuntimeError):
            op(layer, a, b, dest)
        layer.bias_loaded = False
        layer.variance_epsilon = float("nan")
        with self.assertRaises(RuntimeError):
            op(layer, a, b, dest)

    def test_signed_zero_gate(self):
        self.assertEqual(different(torch.tensor([0.], dtype=BF),
                                   torch.tensor([-0.], dtype=BF)), 1)


if __name__ == "__main__":
    unittest.main()
