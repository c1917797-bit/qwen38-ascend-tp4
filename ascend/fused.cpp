/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Qwen3.8 TP4, 910B4. Gating adapted from ops-transformer db36b218,
// experimental/attention/fused_gdn_gating/arch22/fused_gdn_gating_910.h.
// One launch consumes the post-convolution mixed tensor directly. Independent
// AIV groups produce the five dense inputs to the recurrent GDN update.
#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t WIDTH = 128;
constexpr uint32_t HALF_WIDTH = WIDTH / 2;
constexpr uint32_t Q_SIZE = 4 * WIDTH;
constexpr uint32_t QK_SIZE = 2 * Q_SIZE;
constexpr uint32_t HEADS = 12;
constexpr uint32_t V_SIZE = HEADS * WIDTH;
constexpr uint32_t MIXED_SIZE = QK_SIZE + V_SIZE;

template <HardEvent event>
__aicore__ inline void Q38Sync()
{
    SetFlag<event>(EVENT_ID0);
    WaitFlag<event>(EVENT_ID0);
}

// Each copied segment occupies complete UB blocks. The GM gap is in bytes
// and may include padding from a larger backing allocation.
template <uint16_t N, uint32_t SIZE>
__aicore__ inline void ReadMixed(LocalTensor<bfloat16_t> dst, GM_ADDR mixed,
                                uint64_t offset, uint64_t stride)
{
    GlobalTensor<bfloat16_t> src;
    src.SetGlobalBuffer((__gm__ bfloat16_t*)mixed + offset);
    DataCopyPadExtParams<bfloat16_t> noPad{false, 0, 0, static_cast<bfloat16_t>(0)};
    DataCopyExtParams params{N, SIZE * sizeof(bfloat16_t), 0, 0, 0};
    if constexpr (N > 1) {
        const uint64_t gap = (stride - SIZE) * sizeof(bfloat16_t);
        if (gap > 0x7fffffffULL) {
            params.blockCount = 1;
            for (uint32_t r = 0; r < N; ++r) {
                DataCopyPad(dst[r * SIZE], src[r * stride], params, noPad);
            }
            return;
        }
        params.srcStride = static_cast<uint32_t>(gap);
    }
    DataCopyPad(dst, src, params, noPad);
}

template <uint16_t N>
__aicore__ inline void NormalizeQK(GM_ADDR mixed, GM_ADDR q, GM_ADDR k, uint64_t first, uint64_t stride)
{
    constexpr uint8_t ROWS = N * (QK_SIZE / WIDTH);
    constexpr uint32_t SIZE = N * QK_SIZE;
    constexpr uint32_t INV = 2 * SIZE + ROWS * HALF_WIDTH;
    constexpr uint32_t EXPAND = INV + HALF_WIDTH;
    constexpr uint32_t ONE = EXPAND + ROWS * 8;
    GlobalTensor<bfloat16_t> qGm, kGm;
    qGm.SetGlobalBuffer((__gm__ bfloat16_t*)q + first * Q_SIZE);
    kGm.SetGlobalBuffer((__gm__ bfloat16_t*)k + first * Q_SIZE);
    TPipe pipe;
    TBuf<TPosition::VECCALC> bfBuf, fpBuf;
    pipe.InitBuffer(bfBuf, SIZE * sizeof(bfloat16_t));
    pipe.InitBuffer(fpBuf, (ONE + HALF_WIDTH) * sizeof(float));
    auto bf = bfBuf.Get<bfloat16_t>();
    auto x = fpBuf.Get<float>();
    auto square = x[SIZE];
    auto folded = x[2 * SIZE];
    auto inv = x[INV];
    auto expanded = x[EXPAND];
    auto one = x[ONE];

    ReadMixed<N, QK_SIZE>(bf, mixed, first * stride, stride);
    Duplicate(one, 1.0f, HALF_WIDTH);
    Q38Sync<HardEvent::MTE2_V>();
    Cast(x, bf, RoundMode::CAST_NONE, SIZE);
    PipeBarrier<PIPE_V>();
    Mul(square, x, x, SIZE);
    PipeBarrier<PIPE_V>();
    // Keep v17's reduction tree and separate FP32 sqrt/divide operations.
    BinaryRepeatParams pairs{1, 1, 1, 8, 16, 16};
    Add(folded, square, square[HALF_WIDTH], HALF_WIDTH, ROWS, pairs);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(inv, folded, HALF_WIDTH, ROWS, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    Adds(inv, inv, 1.0e-6f, ROWS);
    PipeBarrier<PIPE_V>();
    Sqrt(inv, inv, ROWS);
    PipeBarrier<PIPE_V>();
    Div(inv, one, inv, ROWS);
    PipeBarrier<PIPE_V>();
    Brcb(expanded, inv, static_cast<uint8_t>(ROWS / 8), {1, 8});
    PipeBarrier<PIPE_V>();
    BinaryRepeatParams scale{1, 1, 0, 16, 16, 1};
    Mul(x, x, expanded, HALF_WIDTH, ROWS, scale);
    Mul(x[HALF_WIDTH], x[HALF_WIDTH], expanded, HALF_WIDTH, ROWS, scale);
    PipeBarrier<PIPE_V>();
    UnaryRepeatParams narrow{1, 1, 4, 8};
    Cast(bf, x, RoundMode::CAST_RINT, HALF_WIDTH, static_cast<uint8_t>(2 * ROWS), narrow);
    Q38Sync<HardEvent::V_MTE3>();
    // UB contains [Q0 K0 Q1 K1]. The two strided writes split it in flight.
    constexpr uint16_t BLOCKS = Q_SIZE * sizeof(bfloat16_t) / 32;
    DataCopyParams split{N, BLOCKS, BLOCKS, 0};
    DataCopy(qGm, bf, split);
    DataCopy(kGm, bf[Q_SIZE], split);
}

template <uint16_t N>
__aicore__ inline void CopyV(GM_ADDR mixed, GM_ADDR v, uint64_t first, uint64_t stride)
{
    GlobalTensor<bfloat16_t> vGm;
    vGm.SetGlobalBuffer((__gm__ bfloat16_t*)v + first * V_SIZE);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, N * V_SIZE * sizeof(bfloat16_t));
    auto tile = buf.Get<bfloat16_t>();
    ReadMixed<N, V_SIZE>(tile, mixed, first * stride + QK_SIZE, stride);
    Q38Sync<HardEvent::MTE2_MTE3>();
    DataCopy(vGm, tile, N * V_SIZE);
}

template <uint16_t N>
__aicore__ inline void Gate(GM_ADDR alog, GM_ADDR a, GM_ADDR b, GM_ADDR bias, GM_ADDR g,
                           GM_ADDR beta, uint64_t first, bool bias32)
{
    constexpr uint32_t PITCH = 16;
    constexpr uint32_t LANES = 64;
    constexpr uint32_t VALID = N * PITCH;
    const uint64_t offset = first * HEADS;
    GlobalTensor<float> logGm, biasFpGm, gGm;
    GlobalTensor<bfloat16_t> aGm, bGm, biasBfGm, betaGm;
    logGm.SetGlobalBuffer((__gm__ float*)alog, HEADS);
    aGm.SetGlobalBuffer((__gm__ bfloat16_t*)a + offset, N * HEADS);
    bGm.SetGlobalBuffer((__gm__ bfloat16_t*)b + offset, N * HEADS);
    gGm.SetGlobalBuffer((__gm__ float*)g + offset, N * HEADS);
    betaGm.SetGlobalBuffer((__gm__ bfloat16_t*)beta + offset, N * HEADS);
    TPipe pipe;
    TBuf<TPosition::VECCALC> bfBuf, fpBuf, maskBuf;
    pipe.InitBuffer(bfBuf, (3 * LANES + PITCH) * sizeof(bfloat16_t));
    pipe.InitBuffer(fpBuf, 7 * LANES * sizeof(float));
    pipe.InitBuffer(maskBuf, LANES * sizeof(uint8_t));
    auto aIn = bfBuf.Get<bfloat16_t>();
    auto bIn = aIn[LANES];
    auto betaOut = aIn[2 * LANES];
    auto biasBf = aIn[3 * LANES];
    auto x = fpBuf.Get<float>();
    auto z = x[LANES];
    auto soft = x[2 * LANES];
    auto gOut = x[3 * LANES];
    auto ones = x[4 * LANES];
    auto scale = x[5 * LANES];
    auto shift = x[6 * LANES];
    auto mask = maskBuf.Get<uint8_t>();

    // Only the UB pitch is rounded. GM transfers are exactly 12 values per row.
    DataCopyPadExtParams<float> fpPad{true, 0, 4, 0.0f};
    DataCopyPadExtParams<bfloat16_t> bfPad{true, 0, 4, static_cast<bfloat16_t>(0)};
    DataCopyExtParams fpParams{1, HEADS * sizeof(float), 0, 0, 0};
    DataCopyExtParams bfParams{1, HEADS * sizeof(bfloat16_t), 0, 0, 0};
    DataCopyExtParams inOutBf{N, HEADS * sizeof(bfloat16_t), 0, 0, 0};
    DataCopyExtParams outFp{N, HEADS * sizeof(float), 0, 0, 0};
    DataCopyPad(scale, logGm, fpParams, fpPad);
    if (bias32) {
        biasFpGm.SetGlobalBuffer((__gm__ float*)bias, HEADS);
        DataCopyPad(shift, biasFpGm, fpParams, fpPad);
    } else {
        biasBfGm.SetGlobalBuffer((__gm__ bfloat16_t*)bias, HEADS);
        DataCopyPad(biasBf, biasBfGm, bfParams, bfPad);
    }
    DataCopyPad(aIn, aGm, inOutBf, bfPad);
    DataCopyPad(bIn, bGm, inOutBf, bfPad);
    Duplicate(ones, 1.0f, LANES);
    if constexpr (VALID < LANES) {
        // CompareScalar consumes a full 64-lane vector even for BS1.
        Duplicate(x, 0.0f, LANES);
        Duplicate(z, 0.0f, LANES);
        PipeBarrier<PIPE_V>();
    }
    Q38Sync<HardEvent::MTE2_V>();
    if (!bias32) {
        Cast(shift, biasBf, RoundMode::CAST_NONE, PITCH);
    }
    Exp(scale, scale, PITCH);
    Cast(x, aIn, RoundMode::CAST_NONE, VALID);
    Cast(z, bIn, RoundMode::CAST_NONE, VALID);
    PipeBarrier<PIPE_V>();
    Muls(scale, scale, -1.0f, PITCH);
    Muls(z, z, -1.0f, LANES);
    PipeBarrier<PIPE_V>();
    for (uint32_t r = 1; r < N; ++r) {
        Muls(scale[r * PITCH], scale, 1.0f, PITCH);
        Muls(shift[r * PITCH], shift, 1.0f, PITCH);
    }
    Exp(z, z, LANES);
    PipeBarrier<PIPE_V>();
    Add(x, x, shift, VALID);
    Adds(z, z, 1.0f, LANES);
    PipeBarrier<PIPE_V>();
    Mins(soft, x, 20.0f, LANES);
    CompareScalar(mask, x, 20.0f, CMPMODE::LE, LANES);
    Div(z, ones, z, LANES);
    PipeBarrier<PIPE_V>();
    Exp(soft, soft, LANES);
    Cast(betaOut, z, RoundMode::CAST_RINT, VALID);
    PipeBarrier<PIPE_V>();
    Adds(soft, soft, 1.0f, LANES);
    PipeBarrier<PIPE_V>();
    Ln(soft, soft, LANES);
    PipeBarrier<PIPE_V>();
    Select(gOut, mask, soft, x, SELMODE::VSEL_TENSOR_TENSOR_MODE, LANES);
    PipeBarrier<PIPE_V>();
    Mul(gOut, gOut, scale, VALID);
    Q38Sync<HardEvent::V_MTE3>();
    DataCopyPad(gGm, gOut, outFp);
    DataCopyPad(betaGm, betaOut, inOutBf);
}
} // namespace

// mixed[T,2560] BF16, a/b[T,12] BF16, A_log[12] FP32. spec bit 0 selects
// FP32 bias (default BF16). spec >> 8 is the mixed row stride in elements.
// Launch exactly 3 AIV blocks for BS1 and 32 for BS32.
extern "C" __global__ __aicore__ void q38_fused(
    GM_ADDR mixed, GM_ADDR alog, GM_ADDR a, GM_ADDR b, GM_ADDR bias, GM_ADDR q, GM_ADDR k,
    GM_ADDR v, GM_ADDR g, GM_ADDR beta, uint64_t tokens, uint64_t spec)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint64_t stride = (spec >> 8) == 0 ? MIXED_SIZE : (spec >> 8);
    const bool bias32 = (spec & 1) != 0;
    const uint32_t block = GetBlockIdx();
    if (stride < MIXED_SIZE) {
        return;
    }
    if (tokens == 1) {
        if (block == 0) {
            NormalizeQK<1>(mixed, q, k, 0, stride);
        } else if (block == 1) {
            CopyV<1>(mixed, v, 0, stride);
        } else if (block == 2) {
            Gate<1>(alog, a, b, bias, g, beta, 0, bias32);
        }
    } else if (tokens == 32) {
        if (block < 16) {
            NormalizeQK<2>(mixed, q, k, block * 2, stride);
        } else if (block < 24) {
            CopyV<4>(mixed, v, (block - 16) * 4, stride);
        } else if (block < 32) {
            Gate<4>(alog, a, b, bias, g, beta, (block - 24) * 4, bias32);
        }
    }
}
