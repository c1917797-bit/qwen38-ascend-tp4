// Drop-in alternative to ascend/l2b.cpp on 910B4. Keep the existing
// q38_l2b ABI and launch dimensions: T=1 uses 4 AIVs, T=32 uses 16.
// The adapter only enters this kernel for contiguous BF16 [1,T,4,128].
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
__aicore__ inline void HeadTile(GM_ADDR x, GM_ADDR y, uint32_t block)
{
    static_assert(ROWS == 1 || ROWS == 8, "one partial or complete broadcast group");
    constexpr uint32_t SIZE = ROWS * 128;
    constexpr uint8_t REPEATS = 2 * ROWS;
    constexpr uint32_t VEC_BYTES = LANES * sizeof(float);
    // One static UB layout per specialization. All addresses below are bytes.
    // Stagger the large tile bases by a vector to avoid identical low address
    // bits on contiguous reads and writes. No TPipe buffers or dynamic queues.
    constexpr uint32_t X = SIZE * sizeof(bfloat16_t) + VEC_BYTES;
    constexpr uint32_t SQUARE = X + SIZE * sizeof(float) + VEC_BYTES;
    constexpr uint32_t FOLD = SQUARE + SIZE * sizeof(float) + VEC_BYTES;
    constexpr uint32_t SUM = FOLD + (ROWS + 1) * VEC_BYTES;
    constexpr uint32_t INV = SUM + 2 * VEC_BYTES;
    constexpr uint32_t ONE = INV + VEC_BYTES;
    static_assert(ONE + VEC_BYTES <= 16 * 1024, "L2 UB allocation");
    GlobalTensor<bfloat16_t> in, out;
    in.SetGlobalBuffer((__gm__ bfloat16_t*)x + block * SIZE, SIZE);
    out.SetGlobalBuffer((__gm__ bfloat16_t*)y + block * SIZE, SIZE);
    LocalTensor<bfloat16_t> bf(TPosition::VECCALC, 0, SIZE);
    LocalTensor<float> xf(TPosition::VECCALC, X, SIZE);
    LocalTensor<float> square(TPosition::VECCALC, SQUARE, SIZE);
    LocalTensor<float> folded(TPosition::VECCALC, FOLD, ROWS * LANES);
    LocalTensor<float> sum(TPosition::VECCALC, SUM, LANES);
    LocalTensor<float> inv(TPosition::VECCALC, INV, LANES);
    LocalTensor<float> one(TPosition::VECCALC, ONE, LANES);

    DataCopy(bf, in, SIZE);
    Duplicate(one, 1.0f, LANES);
    if constexpr (ROWS == 1) {
        Duplicate(sum, 0.0f, LANES);
    }
    Fence<HardEvent::MTE2_V>();
    // Every vector operation uses a complete 64-lane mask. Encode repeat
    // strides directly so the widen and square steps need no tail handling.
    UnaryRepeatParams widen{1, 1, 8, 4};
    Cast(xf, bf, RoundMode::CAST_NONE, LANES, REPEATS, widen);
    PipeBarrier<PIPE_V>();
    BinaryRepeatParams contiguous{1, 1, 1, 8, 8, 8};
    Mul(square, xf, xf, LANES, REPEATS, contiguous);
    PipeBarrier<PIPE_V>();
    BinaryRepeatParams pairs{1, 1, 1, 8, 16, 16};
    Add(folded, square, square[LANES], LANES, ROWS, pairs);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(sum, folded, LANES, ROWS, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    // Preserve B's exact FP32 chain, including the separate square root and
    // division. Brcb copies the bits of each of the eight reduction results.
    Brcb(inv, sum, 1, {1, 8});
    PipeBarrier<PIPE_V>();
    Adds(inv, inv, 1.0e-6f, LANES);
    PipeBarrier<PIPE_V>();
    Sqrt(inv, inv, LANES);
    PipeBarrier<PIPE_V>();
    Div(inv, one, inv, LANES);
    PipeBarrier<PIPE_V>();
    BinaryRepeatParams scale{1, 1, 0, 16, 16, 1};
    Mul(xf, xf, inv, LANES, ROWS, scale);
    Mul(xf[LANES], xf[LANES], inv, LANES, ROWS, scale);
    PipeBarrier<PIPE_V>();
    UnaryRepeatParams narrow{1, 1, 4, 8};
    Cast(bf, xf, RoundMode::CAST_RINT, LANES, REPEATS, narrow);
    Fence<HardEvent::V_MTE3>();
    DataCopy(out, bf, SIZE);
    PipeBarrier<PIPE_ALL>();
}
} // namespace

extern "C" __global__ __aicore__ void q38_l2b(GM_ADDR x, GM_ADDR y, uint64_t tokens)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t block = GetBlockIdx();
    if (tokens == 32 && block < 16) {
        HeadTile<8>(x, y, block);
    } else if (tokens == 1 && block < 4) {
        HeadTile<1>(x, y, block);
    }
}
