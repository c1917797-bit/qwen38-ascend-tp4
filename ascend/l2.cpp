// One AIV per 4 heads at T1, 16 heads per AIV on T32. Keep exact reduction.
#include "kernel_operator.h"
using namespace AscendC;
namespace {
constexpr uint32_t LANES = 64;
template <HardEvent event>
__aicore__ inline void Fence()
{
    SetFlag<event>(EVENT_ID0);
    WaitFlag<event>(EVENT_ID0);
}

template <uint8_t ROWS>
__aicore__ inline void Tile(GM_ADDR x, GM_ADDR y, uint32_t block)
{
    static_assert(ROWS == 4 || ROWS == 16);
    constexpr uint32_t SIZE = ROWS * 128;
    constexpr uint32_t FOLD = 2 * SIZE;
    constexpr uint32_t INV = FOLD + ROWS * LANES;
    constexpr uint32_t EXPAND = INV + LANES;
    constexpr uint32_t ONE = EXPAND + (ROWS == 16 ? 128 : 64);
    const uint32_t offset = block * SIZE;
    GlobalTensor<bfloat16_t> in, out;
    in.SetGlobalBuffer((__gm__ bfloat16_t*)x + offset, SIZE);
    out.SetGlobalBuffer((__gm__ bfloat16_t*)y + offset, SIZE);
    TPipe pipe;
    TBuf<TPosition::VECCALC> bfBuf, fpBuf;
    pipe.InitBuffer(bfBuf, SIZE * sizeof(bfloat16_t));
    pipe.InitBuffer(fpBuf, (ONE + LANES) * sizeof(float));
    auto bf = bfBuf.Get<bfloat16_t>();
    auto xf = fpBuf.Get<float>();
    auto square = xf[SIZE];
    auto folded = xf[FOLD];
    auto inv = xf[INV];
    auto expanded = xf[EXPAND];
    auto one = xf[ONE];

    DataCopy(bf, in, SIZE);
    // Hide initialization under the input transfer. Only T1 has a partial broadcast group.
    Duplicate(one, 1.0f, LANES);
    if constexpr (ROWS == 4) Duplicate(inv, 0.0f, LANES);
    Fence<HardEvent::MTE2_V>();
    UnaryRepeatParams widen{1, 1, 8, 4};
    Cast(xf, bf, RoundMode::CAST_NONE, LANES, 2 * ROWS, widen);
    PipeBarrier<PIPE_V>();
    Mul(square, xf, xf, SIZE);
    PipeBarrier<PIPE_V>();
    BinaryRepeatParams pairs{1, 1, 1, 8, 16, 16};
    Add(folded, square, square[LANES], LANES, ROWS, pairs);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(inv, folded, LANES, ROWS, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    // Keep the release FP32 dependency chain, including the reciprocal.
    Adds(inv, inv, 1.0e-6f, ROWS);
    PipeBarrier<PIPE_V>();
    Sqrt(inv, inv, ROWS);
    PipeBarrier<PIPE_V>();
    Div(inv, one, inv, ROWS);
    PipeBarrier<PIPE_V>();
    Brcb(expanded, inv, ROWS == 16 ? 2 : 1, {1, 8});
    PipeBarrier<PIPE_V>();
    BinaryRepeatParams scale{1, 1, 0, 16, 16, 1};
    Mul(xf, xf, expanded, LANES, ROWS, scale);
    Mul(xf[LANES], xf[LANES], expanded, LANES, ROWS, scale);
    PipeBarrier<PIPE_V>();
    UnaryRepeatParams narrow{1, 1, 4, 8};
    Cast(bf, xf, RoundMode::CAST_RINT, LANES, 2 * ROWS, narrow);
    Fence<HardEvent::V_MTE3>();
    DataCopy(out, bf, SIZE);
}

}
extern "C" __global__ __aicore__ void q38_l2(GM_ADDR x, GM_ADDR y, uint64_t tokens)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t block = GetBlockIdx();
    if (tokens == 1 && block == 0) Tile<4>(x, y, block);
    if (tokens == 32 && block < 8) Tile<16>(x, y, block);
}
