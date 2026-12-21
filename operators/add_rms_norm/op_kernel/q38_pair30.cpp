// SPDX-License-Identifier: Apache-2.0
// Qwen3.8 27B TP4, 910B4. A pair of rows shares vector setup and DMA.
// The per-row 80 x 64 fold and rounding points match mode 2 of norm23.
#include "kernel_operator.h"
using namespace AscendC;
namespace {
constexpr uint32_t Width = 5120;
constexpr uint32_t Vec = 64;
constexpr uint8_t Reps = Width / Vec;
constexpr uint32_t Tile = 2 * Width;
constexpr uint32_t BF = 4 * Tile;
constexpr uint32_t FP = 2 * Tile + Width + 5 * Vec;
static_assert(BF * 2 + FP * 4 == 185600, "UB budget");
static_assert(Width == Vec * Reps && Tile % Vec == 0, "aligned row");

} // namespace

extern "C" __global__ __aicore__ void q38_pair30(
    GM_ADDR a, GM_ADDR b, GM_ADDR gamma, GM_ADDR y, GM_ADDR residual,
    uint64_t rows, uint64_t mode, float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint64_t stride = 2ULL * GetBlockNum();
    const uint64_t first = 2ULL * GetBlockIdx();
    if (stride == 0 || first >= rows || rows <= 512 || rows > 8064 || mode != 2) return;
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
    auto bv = av[Tile];
    // Gamma is converted once before the same storage is used for residual.
    auto packed = av[2 * Tile];
    auto out = av[3 * Tile];
    auto x = fp.Get<float>();
    auto z = x[Tile];
    auto w = x[2 * Tile];
    auto sum = w[Width];
    auto inv = sum[2 * Vec];
    auto one = sum[3 * Vec];
    auto scale = sum[4 * Vec];

    const uint32_t initial = first + 1 < rows ? Tile : Width;
    DataCopy(packed, wg, Width);
    DataCopy(av, ag[first * Width], initial);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    DataCopy(bv, bg[first * Width], initial);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    Duplicate(one, 1.0f, Vec);
    // Brcb reads an entire 8-float block, even for one valid row.
    Duplicate(inv, 0.0f, Vec);
    BinaryRepeatParams fold{1,1,1,0,8,0};
    BinaryRepeatParams rowScale{1,1,0,8,8,0};

    for (uint64_t row = first; row < rows; row += stride) {
        const uint8_t n = row + 1 < rows ? 2 : 1;
        const uint32_t count = n * Width;
        const uint64_t offset = row * Width;
        const uint64_t next = row + stride;
        const uint32_t size = next + 1 < rows ? Tile : Width;
        // Issue the next a load when its cast retires. No overwrite of b
        // is allowed until its own separate vector read has retired.
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (row == first) Cast(w, packed, RoundMode::CAST_NONE, Width);
        Cast(x, av, RoundMode::CAST_NONE, count);
        if (next < rows) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            DataCopy(av, ag[next * Width], size);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        Cast(z, bv, RoundMode::CAST_NONE, count);
        if (next < rows) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            DataCopy(bv, bg[next * Width], size);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }
        PipeBarrier<PIPE_V>();
        Add(x, x, z, count);
        PipeBarrier<PIPE_V>();
        // MTE3_V event 0 tracks only the residual store. The previous y
        // store may still be in flight while this tile starts its reduction.
        if (row != first) WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        Cast(packed, x, RoundMode::CAST_RINT, count);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(rg[offset], packed, count);
        if (next < rows) SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        Mul(z, x, x, count);
        Duplicate(sum, 0.0f, n * Vec);
        PipeBarrier<PIPE_V>();
        Muls(z, z, 1.0f / 5120.0f, count);
        PipeBarrier<PIPE_V>();
        // Independent, zero-initialized accumulators. Do not mix rows or
        // change the order of the 80 additions on any of the 64 lanes.
        Add(sum, z, sum, Vec, Reps, fold);
        if (n == 2) Add(sum[Vec], z[Width], sum[Vec], Vec, Reps, fold);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(inv, sum, Vec, n, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Adds(inv, inv, eps, n);
        PipeBarrier<PIPE_V>();
        Sqrt(inv, inv, n);
        PipeBarrier<PIPE_V>();
        Div(inv, one, inv, n);
        PipeBarrier<PIPE_V>();
        Brcb(scale, inv, 1, {1,8});
        PipeBarrier<PIPE_V>();
        Mul(x, x, scale, Vec, Reps, rowScale);
        if (n == 2) Mul(x[Width], x[Width], scale[8], Vec, Reps, rowScale);
        PipeBarrier<PIPE_V>();
        // Event 1 guards only the previous y. Keep the intermediate BF16
        // rounding before gamma multiplication, even for an odd tail.
        if (row != first) WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        Cast(out, x, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();
        Cast(x, out, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Mul(x, x, w, Width);
        if (n == 2) Mul(x[Width], x[Width], w, Width);
        PipeBarrier<PIPE_V>();
        Cast(out, x, RoundMode::CAST_RINT, count);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        DataCopy(yg[offset], out, count);
        if (next < rows) SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }
}
