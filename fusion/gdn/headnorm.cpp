// Qwen3.8 TP4, 910B4. Source [20,T,128] after convolution, Q/K/V widths
// 4/4/12. Each AIV owns a contiguous token range of a single TND output.
#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t WIDTH = 128;
constexpr uint32_t HALF_WIDTH = WIDTH / 2;
constexpr uint32_t Q_HEADS = 4;
constexpr uint32_t V_HEADS = 12;
constexpr uint32_t NORM_TILE = 16;
constexpr uint32_t V_TILE = 24;
constexpr uint32_t V_SIZE = V_TILE * V_HEADS * WIDTH;

template <HardEvent event>
__aicore__ inline void Sync()
{
    SetFlag<event>(EVENT_ID0);
    WaitFlag<event>(EVENT_ID0);
}

// Each DMA reads n contiguous rows of the source head. Its destination
// skips the other heads in UB, leaving a dense TND tile after the last DMA.
// Each 128-element head occupies exactly eight 32-byte blocks.
template <uint32_t HEADS>
__aicore__ inline void LoadTnd(LocalTensor<bfloat16_t> dst, GlobalTensor<bfloat16_t> src,
                              uint64_t tokens, uint64_t start, uint16_t n)
{
    constexpr uint16_t blocks = WIDTH / 16;
    constexpr uint16_t gap = (HEADS - 1) * blocks;
    DataCopyParams params{n, blocks, 0, gap};
    for (uint32_t h = 0; h < HEADS; ++h) {
        DataCopy(dst[h * WIDTH], src[(h * tokens + start) * WIDTH], params);
    }
}

__aicore__ inline void Normalize(GM_ADDR src, GM_ADDR dst, uint64_t tokens, uint64_t first,
                                uint64_t end)
{
    constexpr uint32_t TILE_ROWS = NORM_TILE * Q_HEADS;
    constexpr uint32_t SIZE = TILE_ROWS * WIDTH;
    constexpr uint32_t INV = 2 * SIZE + TILE_ROWS * HALF_WIDTH;
    constexpr uint32_t EXPAND = INV + HALF_WIDTH;
    constexpr uint32_t ONE = EXPAND + TILE_ROWS * 8;
    constexpr uint32_t FP_SIZE = ONE + HALF_WIDTH;
    static_assert(TILE_ROWS == 64 && 4 * (SIZE + FP_SIZE) <= 168 * 1024, "L2 UB budget");
    GlobalTensor<bfloat16_t> in, out;
    in.SetGlobalBuffer((__gm__ bfloat16_t*)src);
    out.SetGlobalBuffer((__gm__ bfloat16_t*)dst);
    TPipe pipe;
    TBuf<TPosition::VECCALC> bfBuf, fpBuf;
    pipe.InitBuffer(bfBuf, 2 * SIZE * sizeof(bfloat16_t));
    pipe.InitBuffer(fpBuf, FP_SIZE * sizeof(float));
    auto bf = bfBuf.Get<bfloat16_t>();
    auto output = bf[SIZE];
    auto xf = fpBuf.Get<float>();
    auto square = xf[SIZE];
    auto folded = xf[2 * SIZE];
    auto inv = xf[INV];
    auto expanded = xf[EXPAND];
    auto one = xf[ONE];

    LoadTnd<Q_HEADS>(bf, in, tokens, first,
                     static_cast<uint16_t>(end - first < NORM_TILE ? end - first : NORM_TILE));
    Duplicate(one, 1.0f, HALF_WIDTH);
    for (uint64_t row = first; row < end; row += NORM_TILE) {
        const uint64_t next = row + NORM_TILE;
        const uint32_t count = static_cast<uint32_t>(next < end ? NORM_TILE : end - row);
        const uint8_t rows = static_cast<uint8_t>(count * Q_HEADS);
        const uint32_t size = rows * WIDTH;
        Sync<HardEvent::MTE2_V>();
        Cast(xf, bf, RoundMode::CAST_NONE, size);
        if (next < end) {
            // The input can be filled during the FP32 arithmetic. The previous
            // BF16 output has its own buffer and an independent MTE3 fence.
            Sync<HardEvent::V_MTE2>();
            LoadTnd<Q_HEADS>(bf, in, tokens, next,
                             static_cast<uint16_t>(end - next < NORM_TILE ? end - next : NORM_TILE));
        }
        if (rows % 8 != 0) {
            Duplicate(inv, 0.0f, TILE_ROWS);
        }
        PipeBarrier<PIPE_V>();
        Mul(square, xf, xf, size);
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams pairs{1, 1, 1, 8, 16, 16};
        Add(folded, square, square[HALF_WIDTH], HALF_WIDTH, rows, pairs);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(inv, folded, HALF_WIDTH, rows, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Adds(inv, inv, 1.0e-6f, rows);
        PipeBarrier<PIPE_V>();
        Sqrt(inv, inv, rows);
        PipeBarrier<PIPE_V>();
        Div(inv, one, inv, rows);
        PipeBarrier<PIPE_V>();
        Brcb(expanded, inv, static_cast<uint8_t>((rows + 7) / 8), {1, 8});
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams scale{1, 1, 0, 16, 16, 1};
        Mul(xf, xf, expanded, HALF_WIDTH, rows, scale);
        Mul(xf[HALF_WIDTH], xf[HALF_WIDTH], expanded, HALF_WIDTH, rows, scale);
        PipeBarrier<PIPE_V>();
        if (row != first) {
            Sync<HardEvent::MTE3_V>();
        }
        UnaryRepeatParams narrow{1, 1, 4, 8};
        Cast(output, xf, RoundMode::CAST_RINT, HALF_WIDTH, static_cast<uint8_t>(2 * rows), narrow);
        Sync<HardEvent::V_MTE3>();
        DataCopy(out[row * Q_HEADS * WIDTH], output, size);
    }
}

__aicore__ inline void ReorderV(GM_ADDR src, GM_ADDR dst, uint64_t tokens, uint64_t first,
                               uint64_t end)
{
    static_assert(2 * V_SIZE * sizeof(bfloat16_t) <= 168 * 1024, "V UB budget");
    GlobalTensor<bfloat16_t> in, out;
    in.SetGlobalBuffer((__gm__ bfloat16_t*)src);
    out.SetGlobalBuffer((__gm__ bfloat16_t*)dst);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 2 * V_SIZE * sizeof(bfloat16_t));
    auto base = buf.Get<bfloat16_t>();
    bool second = false;
    for (uint64_t row = first; row < end; row += V_TILE) {
        const uint16_t n = static_cast<uint16_t>(end - row < V_TILE ? end - row : V_TILE);
        auto tile = base[second ? V_SIZE : 0];
        if (row >= first + 2 * V_TILE) {
            WaitFlag<HardEvent::MTE3_MTE2>(second ? EVENT_ID1 : EVENT_ID0);
        }
        LoadTnd<V_HEADS>(tile, in, tokens, row, n);
        Sync<HardEvent::MTE2_MTE3>();
        DataCopy(out[row * V_HEADS * WIDTH], tile, n * V_HEADS * WIDTH);
        if (row + 2 * V_TILE < end) {
            SetFlag<HardEvent::MTE3_MTE2>(second ? EVENT_ID1 : EVENT_ID0);
        }
        second = !second;
    }
}
} // namespace

// Exactly 32 AIVs: Q 0..7, K 8..15, V 16..31. All split boundaries are
// complete output tokens. No inter-core synchronization or GM workspace.
extern "C" __global__ __aicore__ void q38_headnorm(
    GM_ADDR src, GM_ADDR q, GM_ADDR k, GM_ADDR v, uint64_t tokens)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t block = GetBlockIdx();
    const uint32_t local = block < 16 ? block % 8 : block - 16;
    const uint32_t parts = block < 16 ? 8 : 16;
    const uint64_t first = local * tokens / parts;
    const uint64_t end = (local + 1) * tokens / parts;
    if (first >= end || block >= 32) {
        return;
    }
    const uint64_t headBytes = tokens * WIDTH * sizeof(bfloat16_t);
    if (block < 16) {
        const bool isK = block >= 8;
        Normalize(src + (isK ? Q_HEADS * headBytes : 0), isK ? k : q, tokens, first, end);
    } else {
        ReorderV(src + 2 * Q_HEADS * headBytes, v, tokens, first, end);
    }
}
