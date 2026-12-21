// SPDX-License-Identifier: Apache-2.0
// AIV batch memcpy, one owner per row. The three arrays live in device GM.
// Each positive row describes a valid byte range. Rows must be independent,
// and no destination may overlap the pointer or size tables.
#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t TILE = 48U * 1024U;

// Two UB tiles. A tile is not overwritten until MTE3 has consumed it.
// Neither the short path nor the final two transfers leave an event pending.
template <bool second>
__aicore__ inline void Move(LocalTensor<uint8_t> tile, uint64_t from, uint64_t to,
                            uint32_t length, bool reused, bool again)
{
    constexpr auto slot = second ? EVENT_ID1 : EVENT_ID0;
    GlobalTensor<uint8_t> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<GM_ADDR>(from), length);
    dst.SetGlobalBuffer(reinterpret_cast<GM_ADDR>(to), length);
    const bool direct = ((from | to | length) & 31U) == 0;
    if (reused) {
        WaitFlag<HardEvent::MTE3_MTE2>(slot);
    }
    if (direct) {
        DataCopy(tile, src, length);
    } else {
        DataCopyExtParams p{1, length, 0, 0, 0};
        DataCopyPadExtParams<uint8_t> pad{true, 0, static_cast<uint8_t>((-length) & 31U), 0};
        DataCopyPad(tile, src, p, pad);
    }
    SetFlag<HardEvent::MTE2_MTE3>(slot);
    WaitFlag<HardEvent::MTE2_MTE3>(slot);
    if (direct) {
        DataCopy(dst, tile, length);
    } else {
        DataCopyExtParams p{1, length, 0, 0, 0};
        DataCopyPad(dst, tile, p);
    }
    if (again) {
        SetFlag<HardEvent::MTE3_MTE2>(slot);
    }
}

__aicore__ inline void Row(LocalTensor<uint8_t> ub, uint64_t from, uint64_t to, uint32_t bytes)
{
    // Both 15360-byte Conv and mixed 1..16385-byte tails use only one DMA pair.
    if (bytes <= TILE) {
        Move<false>(ub, from, to, bytes, false, false);
        return;
    }
    // Mamba may shift data inside a Conv row. Each read is complete before
    // its matching write. For a shift to the right, walk the row backwards.
    const bool reverse = to > from && to - from < bytes;
    auto other = ub[TILE];
    for (uint32_t done = 0; done < bytes; done += 2U * TILE) {
        const uint32_t left = bytes - done;
        const uint32_t n = left < TILE ? left : TILE;
        const uint32_t off = reverse ? left - n : done;
        Move<false>(ub, from + off, to + off, n, done != 0, left > 2U * TILE);
        if (left > TILE) {
            const uint32_t m = left - TILE < TILE ? left - TILE : TILE;
            const uint32_t pos = reverse ? left - TILE - m : done + TILE;
            Move<true>(other, from + pos, to + pos, m, done != 0, left > 3U * TILE);
        }
    }
}
} // namespace

extern "C" __global__ __aicore__ void q38_memcpy(
    GM_ADDR srcs, GM_ADDR dsts, GM_ADDR sizes, uint64_t n)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint64_t block = GetBlockIdx();
    const uint64_t blocks = GetBlockNum();
    if (block >= n || !blocks) return;
    auto lengths = reinterpret_cast<__gm__ int32_t*>(sizes);
    auto reads = reinterpret_cast<__gm__ uint64_t*>(srcs);
    auto writes = reinterpret_cast<__gm__ uint64_t*>(dsts);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 2U * TILE);
    auto ub = buf.Get<uint8_t>();
    bool busy = false;
    uint64_t lane = block;
    for (uint64_t base = 0; base < n; base += blocks) {
        const uint64_t row = base + lane;
        // Rotate adjacent owners between waves. A 32-row stride otherwise
        // pins every large SSM row to the same half of the 32 AIVs.
        if (!(blocks & 1U)) lane ^= 1U;
        if (row >= n) break;
        const int32_t length = lengths[row];
        if (length <= 0) continue;
        const uint64_t from = reads[row];
        const uint64_t to = writes[row];
        if (from == to) continue;
        if (busy) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
        }
        Row(ub, from, to, static_cast<uint32_t>(length));
        busy = true;
    }
}
