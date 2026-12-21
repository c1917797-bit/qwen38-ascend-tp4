// Qwen3.8 TP4, Ascend 910B4. One logical row is one contiguous BF16 head.
// kind 0: L2(x), eps inside rsqrt. Only x and y are accessed.
// kind 1: RMS(x) * weight * (z * sigmoid(z)), plus one FP32 rstd per row.
#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t WIDTH = 128;
constexpr uint32_t HALF_WIDTH = 64;

template <HardEvent event>
__aicore__ inline void Q38Sync()
{
    SetFlag<event>(EVENT_ID0);
    WaitFlag<event>(EVENT_ID0);
}

template <bool GATED, uint32_t TILE_ROWS>
__aicore__ inline void Q38TileNorm(GM_ADDR x, GM_ADDR z, GM_ADDR weight, GM_ADDR y, GM_ADDR rstd,
                                    uint64_t rows, float eps)
{
    static_assert(TILE_ROWS <= 64 && TILE_ROWS % 8 == 0, "Brcb groups and rstd vector");
    constexpr uint32_t ELEMENTS = WIDTH * TILE_ROWS;
    constexpr bool PREFETCH = TILE_ROWS >= 32;
    constexpr uint32_t INPUT_BF = GATED ? (2 * ELEMENTS + WIDTH) : ELEMENTS;
    constexpr uint32_t OUTPUT_START = PREFETCH ? INPUT_BF : 0;
    constexpr uint32_t BF_SIZE = INPUT_BF + (PREFETCH ? ELEMENTS : 0);
    constexpr uint32_t WORK = GATED ? (2 * ELEMENTS) : ELEMENTS;
    constexpr uint32_t FOLD = WORK + ELEMENTS;
    constexpr uint32_t INV = FOLD + TILE_ROWS * HALF_WIDTH;
    constexpr uint32_t EXPAND = INV + HALF_WIDTH;
    constexpr uint32_t WEIGHT = EXPAND + TILE_ROWS * 8;
    constexpr uint32_t ONE = WEIGHT + (GATED ? WIDTH : 0);
    constexpr uint32_t FP_SIZE = ONE + HALF_WIDTH;
    // Largest specialization: 49,408 BF16-buffer bytes and 117,760 FP32-buffer bytes.
    static_assert(BF_SIZE * 2 + FP_SIZE * 4 <= 168 * 1024, "Q38 norm UB budget");
    const uint64_t step = static_cast<uint64_t>(GetBlockNum()) * TILE_ROWS;
    const uint64_t first = static_cast<uint64_t>(GetBlockIdx()) * TILE_ROWS;
    if (first >= rows || step == 0) {
        return;
    }
    GlobalTensor<bfloat16_t> xGm, zGm, weightGm, yGm;
    GlobalTensor<float> rstdGm;
    xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x);
    yGm.SetGlobalBuffer((__gm__ bfloat16_t*)y);
    if constexpr (GATED) {
        zGm.SetGlobalBuffer((__gm__ bfloat16_t*)z);
        weightGm.SetGlobalBuffer((__gm__ bfloat16_t*)weight);
        rstdGm.SetGlobalBuffer((__gm__ float*)rstd);
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> bfBuf, fpBuf;
    pipe.InitBuffer(bfBuf, BF_SIZE * sizeof(bfloat16_t));
    pipe.InitBuffer(fpBuf, FP_SIZE * sizeof(float));
    auto bf = bfBuf.Get<bfloat16_t>();
    auto output = bf[OUTPUT_START];
    auto fp = fpBuf.Get<float>();
    auto xf = fp;
    auto zf = fp[ELEMENTS];  // Unused in the L2 specialization.
    auto work = fp[WORK];
    auto folded = fp[FOLD];
    auto inv = fp[INV];
    auto expanded = fp[EXPAND];
    auto w = fp[WEIGHT];
    auto one = fp[ONE];
    if constexpr (GATED) {
        DataCopy(bf[2 * ELEMENTS], weightGm, WIDTH);
    }
    Duplicate(one, 1.0f, HALF_WIDTH);
    if constexpr (PREFETCH) {
        const uint32_t size0 = static_cast<uint32_t>(rows - first < TILE_ROWS ? rows - first : TILE_ROWS) * WIDTH;
        DataCopy(bf, xGm[first * WIDTH], size0);
        if constexpr (GATED) {
            DataCopy(bf[ELEMENTS], zGm[first * WIDTH], size0);
        }
    }

    // All full tiles own a separate 32-byte rstd block. Only the final
    // tile may be partial, and its store is bounded to the actual byte count.
    for (uint64_t row = first; row < rows; row += step) {
        const uint8_t n = static_cast<uint8_t>(rows - row < TILE_ROWS ? rows - row : TILE_ROWS);
        const uint32_t size = static_cast<uint32_t>(n) * WIDTH;
        const uint64_t offset = row * WIDTH;
        if constexpr (!PREFETCH) {
            DataCopy(bf, xGm[offset], size);
            if constexpr (GATED) {
                DataCopy(bf[ELEMENTS], zGm[offset], size);
            }
        }
        Q38Sync<HardEvent::MTE2_V>();
        Cast(xf, bf, RoundMode::CAST_NONE, size);
        if constexpr (GATED) {
            if (row == first) {
                Cast(w, bf[2 * ELEMENTS], RoundMode::CAST_NONE, WIDTH);
            }
            Cast(zf, bf[ELEMENTS], RoundMode::CAST_NONE, size);
        }
        if constexpr (PREFETCH) {
            // The input buffer is free after Cast. Fetch the next tile while
            // this tile runs on V. Its output has a separate BF16 buffer.
            const uint64_t next = row + step;
            if (next < rows) {
                const uint32_t nextSize =
                    static_cast<uint32_t>(rows - next < TILE_ROWS ? rows - next : TILE_ROWS) * WIDTH;
                Q38Sync<HardEvent::V_MTE2>();
                DataCopy(bf, xGm[next * WIDTH], nextSize);
                if constexpr (GATED) {
                    DataCopy(bf[ELEMENTS], zGm[next * WIDTH], nextSize);
                }
            }
            if (row != first) {
                // Both the previous BF16 output and its FP32 inv vector are
                // still MTE3 sources until this fence.
                Q38Sync<HardEvent::MTE3_V>();
            }
        }
        // Brcb consumes complete eight-lane groups. Initialize the tail.
        if (n % 8 != 0) {
            Duplicate(inv, 0.0f, TILE_ROWS);
        }
        PipeBarrier<PIPE_V>();

        // Fold opposite 64-lane halves, then one vector reduction per row.
        Mul(work, xf, xf, size);
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams pairs{1, 1, 1, 8, 16, 16};
        Add(folded, work, work[HALF_WIDTH], HALF_WIDTH, n, pairs);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(inv, folded, HALF_WIDTH, n, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        if constexpr (GATED) {
            Muls(inv, inv, 1.0f / 128.0f, n);
            PipeBarrier<PIPE_V>();
        }
        Adds(inv, inv, eps, n);
        PipeBarrier<PIPE_V>();
        // Actual release .npubin uses VSQRT followed by VDIV for both operations.
        Sqrt(inv, inv, n);
        PipeBarrier<PIPE_V>();
        Div(inv, one, inv, n);
        PipeBarrier<PIPE_V>();
        Brcb(expanded, inv, static_cast<uint8_t>((n + 7) / 8), {1, 8});
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams scale{1, 1, 0, 16, 16, 1};
        Mul(xf, xf, expanded, HALF_WIDTH, n, scale);
        Mul(xf[HALF_WIDTH], xf[HALF_WIDTH], expanded, HALF_WIDTH, n, scale);
        PipeBarrier<PIPE_V>();

        if constexpr (GATED) {
            BinaryRepeatParams affine{1, 1, 1, 16, 16, 0};
            Mul(xf, xf, w, HALF_WIDTH, n, affine);
            Mul(xf[HALF_WIDTH], xf[HALF_WIDTH], w[HALF_WIDTH], HALF_WIDTH, n, affine);
            Muls(work, zf, -1.0f, size);
            PipeBarrier<PIPE_V>();
            Exp(work, work, size);
            PipeBarrier<PIPE_V>();
            Adds(work, work, 1.0f, size);
            PipeBarrier<PIPE_V>();
            // The original compiler folds z * sigmoid(z) into z / (1 + exp(-z)).
            Div(work, zf, work, size);
            PipeBarrier<PIPE_V>();
            Mul(xf, xf, work, size);
            PipeBarrier<PIPE_V>();
        }

        UnaryRepeatParams narrow{1, 1, 4, 8};
        Cast(output, xf, RoundMode::CAST_RINT, HALF_WIDTH, static_cast<uint8_t>(2 * n), narrow);
        Q38Sync<HardEvent::V_MTE3>();
        DataCopy(yGm[offset], output, size);
        if constexpr (GATED) {
            if (n % 8 == 0) {
                DataCopy(rstdGm[row], inv, static_cast<uint32_t>(n));
            } else {
                DataCopyExtParams tail{1, static_cast<uint32_t>(n * sizeof(float)), 0, 0, 0};
                DataCopyPad(rstdGm[row], inv, tail);
            }
        }
        if constexpr (!PREFETCH) {
            if (row + step < rows) {
                Q38Sync<HardEvent::MTE3_MTE2>();
            }
        }
    }
}
} // namespace

extern "C" __global__ __aicore__ void q38_norm(GM_ADDR x, GM_ADDR z, GM_ADDR weight, GM_ADDR y,
                                                GM_ADDR rstd, uint64_t rows, uint64_t kind, float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    // The existing launcher may submit more blocks than there are tiles.
    // Inactive blocks exit before allocating UB. No host ABI change is needed.
    if (kind == 0) {
        if (rows <= 256) {
            Q38TileNorm<false, 8>(x, z, weight, y, rstd, rows, eps);
        } else if (rows <= 1024) {
            Q38TileNorm<false, 32>(x, z, weight, y, rstd, rows, eps);
        } else {
            Q38TileNorm<false, 64>(x, z, weight, y, rstd, rows, eps);
        }
    } else if (kind == 1) {
        if (rows <= 128) {
            Q38TileNorm<true, 8>(x, z, weight, y, rstd, rows, eps);
        } else if (rows <= 512) {
            Q38TileNorm<true, 16>(x, z, weight, y, rstd, rows, eps);
        } else if (rows <= 1024) {
            Q38TileNorm<true, 32>(x, z, weight, y, rstd, rows, eps);
        } else {
            Q38TileNorm<true, 64>(x, z, weight, y, rstd, rows, eps);
        }
    }
}
