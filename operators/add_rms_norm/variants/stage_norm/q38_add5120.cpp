// SPDX-License-Identifier: Apache-2.0
// Qwen3.8 27B on 910B4. BF16 add + RMSNorm + gamma, no bias, no saved rstd.
// The 64-lane reduction order follows vLLM-Ascend add_rms_norm_bias,
// op_kernel/rms_norm_base.h, revision a9cf49dea. Rounding is probed on the
// actual CANN release. The residual is written directly into its final slice.
#include "kernel_operator.h"
using namespace AscendC;
namespace {
constexpr uint32_t Width = 5120;
constexpr uint32_t Vec = 64;
constexpr uint8_t Reps = Width / Vec;
constexpr uint32_t BF = 5 * Width;
constexpr uint32_t FP = 3 * Width + 4 * Vec;
static_assert(BF * 2 + FP * 4 <= 128 * 1024, "UB budget");
template <HardEvent event>
__aicore__ inline void fence5120()
{
    SetFlag<event>(EVENT_ID0);
    WaitFlag<event>(EVENT_ID0);
}
}

extern "C" __global__ __aicore__ void q38_add5120(
    GM_ADDR a, GM_ADDR b, GM_ADDR gamma, GM_ADDR y, GM_ADDR residual,
    uint64_t rows, uint64_t mode, float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint64_t stride = GetBlockNum();
    const uint64_t first = GetBlockIdx();
    if (stride == 0 || first >= rows || mode > 7) return;
    GlobalTensor<bfloat16_t> ag, bg, wg, yg, rg;
    ag.SetGlobalBuffer((__gm__ bfloat16_t*)a, rows * Width);
    bg.SetGlobalBuffer((__gm__ bfloat16_t*)b, rows * Width);
    wg.SetGlobalBuffer((__gm__ bfloat16_t*)gamma, Width);
    yg.SetGlobalBuffer((__gm__ bfloat16_t*)y, rows * Width);
    rg.SetGlobalBuffer((__gm__ bfloat16_t*)residual, rows * Width);
    TPipe p;
    TBuf<TPosition::VECCALC> bf, fp;
    p.InitBuffer(bf, BF * 2);
    p.InitBuffer(fp, FP * 4);
    auto av = bf.Get<bfloat16_t>();
    auto bv = av[Width];
    auto wv = av[2 * Width];
    auto yv = av[3 * Width];
    auto rv = av[4 * Width];
    auto x = fp.Get<float>();
    auto z = x[Width];
    auto w = x[2 * Width];
    auto sum = x[3 * Width];
    auto inv = sum[Vec];
    auto one = sum[2 * Vec];
    auto scale = sum[3 * Vec];
    DataCopy(wv, wg, Width);
    DataCopy(av, ag[first * Width], Width);
    DataCopy(bv, bg[first * Width], Width);
    Duplicate(one, 1.0f, Vec);
    Duplicate(inv, 0.0f, Vec);
    BinaryRepeatParams fold{1,1,1,0,8,0};
    BinaryRepeatParams rowScale{1,1,0,8,8,0};

    for (uint64_t row = first; row < rows; row += stride) {
        fence5120<HardEvent::MTE2_V>();
        if (row == first) Cast(w, wv, RoundMode::CAST_NONE, Width);
        Cast(x, av, RoundMode::CAST_NONE, Width);
        Cast(z, bv, RoundMode::CAST_NONE, Width);
        if (row + stride < rows) {
            // Only av and bv are recycled by MTE2 while V computes this row.
            fence5120<HardEvent::V_MTE2>();
            DataCopy(av, ag[(row + stride) * Width], Width);
            DataCopy(bv, bg[(row + stride) * Width], Width);
        }
        PipeBarrier<PIPE_V>();
        Add(x, x, z, Width);
        if (row != first) fence5120<HardEvent::MTE3_V>();
        PipeBarrier<PIPE_V>();
        Cast(rv, x, RoundMode::CAST_RINT, Width);
        PipeBarrier<PIPE_V>();
        // bit 0 selects BF16 residual as normalization input.
        if (mode & 1) {
            Cast(x, rv, RoundMode::CAST_NONE, Width);
            PipeBarrier<PIPE_V>();
        }
        Mul(z, x, x, Width);
        Duplicate(sum, 0.0f, Vec);
        PipeBarrier<PIPE_V>();
        // bit 2 applies the mean scale after the sum instead of per lane.
        if ((mode & 4) == 0) {
            Muls(z, z, 1.0f / 5120.0f, Width);
            PipeBarrier<PIPE_V>();
        }
        Add(sum, z, sum, Vec, Reps, fold);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(inv, sum, Vec, 1, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        if (mode & 4) {
            Muls(inv, inv, 1.0f / 5120.0f, 1);
            PipeBarrier<PIPE_V>();
        }
        Adds(inv, inv, eps, 1);
        PipeBarrier<PIPE_V>();
        Sqrt(inv, inv, 1);
        PipeBarrier<PIPE_V>();
        Div(inv, one, inv, 1);
        PipeBarrier<PIPE_V>();
        // Expand inv[0] to eight contiguous floats, then repeat that one
        // 32-byte block at zero stride for all 80 vector instructions.
        Brcb(scale, inv, 1, {1,8});
        PipeBarrier<PIPE_V>();
        Mul(x, x, scale, Vec, Reps, rowScale);
        PipeBarrier<PIPE_V>();
        // bit 1 rounds the normalized value before multiplying by gamma.
        if (mode & 2) {
            Cast(yv, x, RoundMode::CAST_RINT, Width);
            PipeBarrier<PIPE_V>();
            Cast(x, yv, RoundMode::CAST_NONE, Width);
            PipeBarrier<PIPE_V>();
        }
        Mul(x, x, w, Width);
        PipeBarrier<PIPE_V>();
        Cast(yv, x, RoundMode::CAST_RINT, Width);
        fence5120<HardEvent::V_MTE3>();
        DataCopy(yg[row * Width], yv, Width);
        DataCopy(rg[row * Width], rv, Width);
    }
}
