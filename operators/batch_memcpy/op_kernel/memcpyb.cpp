// SPDX-License-Identifier: Apache-2.0
// Device-resident memcpy descriptor tables. The caller supplies independent
// rows, valid positive-length spans, and address tables outside the outputs.
#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t TILE = 64U * 1024U;
constexpr uint32_t LARGE = 2U * TILE;
using CopyQueue = TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 2>;

// Convolution and mixed short tails: one GM->UB and one UB->GM transfer.
// The padded primitive accepts an unaligned GM base and an exact byte count.
__aicore__ inline void ShortCopy(TPipe& pipe, uint64_t from, uint64_t to, uint32_t bytes)
{
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, TILE);
    auto ub = buf.Get<uint8_t>();
    GlobalTensor<uint8_t> in, out;
    in.SetGlobalBuffer(reinterpret_cast<GM_ADDR>(from), bytes);
    out.SetGlobalBuffer(reinterpret_cast<GM_ADDR>(to), bytes);
    DataCopyExtParams p{1, bytes, 0, 0, 0};
    DataCopyPadExtParams<uint8_t> pad{true, 0, static_cast<uint8_t>((-bytes) & 31U), 0};
    DataCopyPad(ub, in, p, pad);
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    DataCopyPad(out, ub, p);
}

__aicore__ inline void StreamCopy(CopyQueue& q, uint64_t from, uint64_t to, uint32_t bytes)
{
    GlobalTensor<uint8_t> in, out;
    in.SetGlobalBuffer(reinterpret_cast<GM_ADDR>(from), bytes);
    out.SetGlobalBuffer(reinterpret_cast<GM_ADDR>(to), bytes);
    const bool reverse = to > from && to - from < bytes;
    for (uint32_t done = 0; done < bytes; done += TILE) {
        const uint32_t left = bytes - done;
        const uint32_t len = left < TILE ? left : TILE;
        const uint32_t offset = reverse ? left - len : done;
        const bool direct = ((from | to | offset | len) & 31U) == 0;
        auto tile = q.AllocTensor<uint8_t>();
        DataCopyExtParams p{1, len, 0, 0, 0};
        if (direct) {
            DataCopy(tile, in[offset], len);
        } else {
            DataCopyPadExtParams<uint8_t> pad{true, 0, static_cast<uint8_t>((-len) & 31U), 0};
            DataCopyPad(tile, in[offset], p, pad);
        }
        q.EnQue(tile);
        auto ready = q.DeQue<uint8_t>();
        if (direct) {
            DataCopy(out[offset], ready, len);
        } else {
            DataCopyPad(out[offset], ready, p);
        }
        q.FreeTensor(ready);
    }
}

__aicore__ inline void Partition(CopyQueue& q, GM_ADDR srcs, GM_ADDR dsts, GM_ADDR sizes,
                                 uint64_t row, uint64_t lane, uint64_t lanes, bool owner)
{
    const int32_t length = reinterpret_cast<__gm__ int32_t*>(sizes)[row];
    if (length <= 0 || (!owner && static_cast<uint32_t>(length) < LARGE)) return;
    const uint32_t bytes = static_cast<uint32_t>(length);
    const uint64_t from = reinterpret_cast<__gm__ uint64_t*>(srcs)[row];
    const uint64_t to = reinterpret_cast<__gm__ uint64_t*>(dsts)[row];
    if (from == to) return;
    const uint64_t distance = to > from ? to - from : from - to;
    // A row with any internal overlap has exactly one owner. Only split at
    // whole 32-byte destination boundaries. The last lane takes any tail.
    if (lanes > 1 && bytes >= LARGE && distance >= bytes && !(to & 31U)) {
        const uint64_t units = bytes / 32U;
        const uint32_t start = static_cast<uint32_t>(lane * units / lanes) * 32U;
        const uint32_t end = lane + 1 == lanes ? bytes :
            static_cast<uint32_t>((lane + 1) * units / lanes) * 32U;
        if (start < end) StreamCopy(q, from + start, to + start, end - start);
    } else if (owner) {
        StreamCopy(q, from, to, bytes);
    }
}
} // namespace

extern "C" __global__ __aicore__ void q38_memcpyb(
    GM_ADDR srcs, GM_ADDR dsts, GM_ADDR sizes, uint64_t n)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint64_t block = GetBlockIdx();
    const uint64_t blocks = GetBlockNum();
    if (!n || !blocks) return;
    TPipe pipe;
    CopyQueue q;
    if (n == blocks) {
        // No divisors, queues or repeated scalar table reads on the short path.
        const int32_t length = reinterpret_cast<__gm__ int32_t*>(sizes)[block];
        if (length <= 0) return;
        const uint64_t from = reinterpret_cast<__gm__ uint64_t*>(srcs)[block];
        const uint64_t to = reinterpret_cast<__gm__ uint64_t*>(dsts)[block];
        if (from == to) return;
        if (static_cast<uint32_t>(length) <= TILE) {
            ShortCopy(pipe, from, to, static_cast<uint32_t>(length));
        } else {
            pipe.InitBuffer(q, 2, TILE);
            StreamCopy(q, from, to, static_cast<uint32_t>(length));
        }
        return;
    }
    pipe.InitBuffer(q, 2, TILE);
    if (n < blocks) {
        const uint64_t row = block % n;
        const uint64_t lane = block / n;
        Partition(q, srcs, dsts, sizes, row, lane, 1 + (blocks - 1 - row) / n, lane == 0);
    } else if (!(blocks & 1U)) {
        // In a 48-layer Mamba copy list this maps both AIVs to each large
        // SSM row, instead of giving one AIV three SSMs and its neighbor none.
        const uint64_t lane = block & 1U;
        for (uint64_t row = block - lane; row < n; row += blocks) {
            Partition(q, srcs, dsts, sizes, row, lane, 2, lane == 0);
            if (row + 1 < n) Partition(q, srcs, dsts, sizes, row + 1, lane, 2, lane == 1);
        }
    } else {
        for (uint64_t row = block; row < n; row += blocks) {
            Partition(q, srcs, dsts, sizes, row, 0, 1, true);
        }
    }
}
