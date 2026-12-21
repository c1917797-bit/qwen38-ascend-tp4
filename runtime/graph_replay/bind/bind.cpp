// SPDX-License-Identifier: Apache-2.0
// q38_bind. Each AIV owns one contiguous slice or one small strided gather.
// The descriptors are kernel arguments, so no extra device table is needed.
#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t CAPACITY = 32768;

__aicore__ inline void Transfer(uint64_t src, uint64_t dst, uint64_t desc,
                                uint32_t part, uint32_t chunk)
{
    uint32_t width = static_cast<uint32_t>(desc & 0xffffffU);
    uint32_t rows = static_cast<uint32_t>((desc >> 24) & 255U);
    const uint32_t gap = static_cast<uint32_t>((desc >> 32) & 0x3ffffffU);
    if (rows == 0) {
        // Contiguous. Each block except the last copies a whole chunk.
        const uint32_t off = part * chunk;
        src += off;
        dst += off;
        width = width - off < chunk ? width - off : chunk;
        rows = 1;
    }

    GlobalTensor<uint8_t> in, out;
    in.SetGlobalBuffer(reinterpret_cast<GM_ADDR>(src), rows * width + (rows - 1ULL) * gap);
    out.SetGlobalBuffer(reinterpret_cast<GM_ADDR>(dst), rows * width);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, CAPACITY);
    auto tile = buf.Get<uint8_t>();
    const bool direct = ((src | dst | width | gap) & 31U) == 0 && rows == 1;
    if (direct) {
        DataCopy(tile, in, width);
    } else {
        // GM strides and lengths are bytes. Only the UB pitch rounds to 32.
        DataCopyExtParams params{static_cast<uint16_t>(rows), width, gap, 0, 0};
        DataCopyPadExtParams<uint8_t> pad{true, 0, static_cast<uint8_t>((-width) & 31U), 0};
        DataCopyPad(tile, in, params, pad);
    }
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    if (direct) {
        DataCopy(out, tile, width);
    } else {
        DataCopyExtParams params{static_cast<uint16_t>(rows), width, 0, 0, 0};
        DataCopyPad(out, tile, params);
    }
}
} // namespace

// Keep a flat 37-word ABI. No indexing of an assumed contiguous argument stack.
#define BIND_PAIR(i) uint64_t src##i, uint64_t dst##i, uint64_t desc##i
extern "C" __global__ __aicore__ void q38_bind(
    uint64_t chunk, BIND_PAIR(0), BIND_PAIR(1), BIND_PAIR(2), BIND_PAIR(3),
    BIND_PAIR(4), BIND_PAIR(5), BIND_PAIR(6), BIND_PAIR(7), BIND_PAIR(8),
    BIND_PAIR(9), BIND_PAIR(10), BIND_PAIR(11))
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t block = GetBlockIdx();
    uint32_t begin = 0;
    // The top six bits of each descriptor identify the exclusive block end.
    // Select the source first, then use a single UB buffer and a single DMA pair.
    uint64_t src = 0, dst = 0, desc = 0;
#define SELECT_PAIR(i, prev)                                      \
    if (block < (desc##i >> 58)) {                               \
        src = src##i; dst = dst##i; desc = desc##i;              \
        begin = static_cast<uint32_t>((prev) >> 58);             \
    } else
    SELECT_PAIR(0, 0ULL) SELECT_PAIR(1, desc0) SELECT_PAIR(2, desc1)
    SELECT_PAIR(3, desc2) SELECT_PAIR(4, desc3) SELECT_PAIR(5, desc4)
    SELECT_PAIR(6, desc5) SELECT_PAIR(7, desc6) SELECT_PAIR(8, desc7)
    SELECT_PAIR(9, desc8) SELECT_PAIR(10, desc9) SELECT_PAIR(11, desc10)
    { return; }
#undef SELECT_PAIR
    Transfer(src, dst, desc, block - begin, static_cast<uint32_t>(chunk));
}
#undef BIND_PAIR
