# SPDX-License-Identifier: Apache-2.0
"""构建设备指针表，复制一段卷积状态和一段 SSM 状态。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common.example import run
from common.op_cases import compare


def example(torch):
    from operators.batch_memcpy.torch_binding import batch_memcpy_kernel

    sizes = [15360, 786432]
    offsets = [32, 32 + sizes[0] + 32]
    total = offsets[-1] + sizes[-1] + 32
    data = torch.randint(0, 256, (total,), dtype=torch.uint8, device="cpu")
    expected = torch.full_like(data, 0xA7)
    src, dst = data.npu(), expected.npu()
    for pos, length in zip(offsets, sizes):
        expected[pos:pos + length] = data[pos:pos + length]

    def addresses(buffer):
        pointers = [buffer.data_ptr() + pos for pos in offsets]
        return torch.tensor(pointers, dtype=torch.uint64, device="cpu").npu()

    reads, writes = addresses(src), addresses(dst)
    lengths = torch.tensor(sizes, dtype=torch.int32, device="cpu").npu()
    batch_memcpy_kernel[(len(sizes),)](reads, writes, lengths)
    # 指针表不持有设备内存，等待异步拷贝完成后才能释放输入。
    torch.npu.synchronize()
    compare(data, src)
    return expected, dst


if __name__ == "__main__":
    run("batch_memcpy", example)
