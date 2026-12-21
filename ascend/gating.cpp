/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Adapted from ops-transformer db36b218, experimental/attention/fused_gdn_gating,
// arch22/fused_gdn_gating_910.h. Direct AIV entry for Qwen3.8 TP4 on 910B4.
// The caller supplies dense [T,12] BF16 a/b, FP32 A_log[12], and BF16/FP32 bias[12].
// The two contiguous results are FP32 g and BF16 beta, each with T*12 values.
#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t HEADS = 12;
constexpr uint32_t PITCH = 16;
constexpr uint32_t GROUP_ROWS = 4;
constexpr uint32_t LANES = GROUP_ROWS * PITCH;
constexpr uint32_t MAX_ROWS = 128;
constexpr uint32_t CAPACITY = MAX_ROWS * PITCH;

template <HardEvent event>
__aicore__ inline void GateFence()
{
    SetFlag<event>(EVENT_ID0);
    WaitFlag<event>(EVENT_ID0);
}
} // namespace

extern "C" __global__ __aicore__ void q38_gating(GM_ADDR alog, GM_ADDR a, GM_ADDR b, GM_ADDR bias,
                                                 GM_ADDR g, GM_ADDR beta, uint64_t tokens, uint64_t bias32)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint64_t blocks = GetBlockNum();
    if (tokens == 0 || blocks == 0) {
        return;
    }
    // Four consecutive rows occupy three full BF16 DMA blocks. All core
    // boundaries are aligned for both outputs. Only the final group can be short.
    const uint64_t groups = (tokens + GROUP_ROWS - 1) / GROUP_ROWS;
    const uint64_t perBlock = (groups + blocks - 1) / blocks;
    const uint64_t tile = perBlock * GROUP_ROWS > MAX_ROWS ? MAX_ROWS : perBlock * GROUP_ROWS;
    const uint64_t first = GetBlockIdx() * tile;
    if (first >= tokens) {
        return;
    }
    const uint64_t step = blocks * tile;

    GlobalTensor<float> logGm, biasFpGm, gGm;
    GlobalTensor<bfloat16_t> aGm, bGm, biasBfGm, betaGm;
    logGm.SetGlobalBuffer((__gm__ float*)alog, HEADS);
    aGm.SetGlobalBuffer((__gm__ bfloat16_t*)a, tokens * HEADS);
    bGm.SetGlobalBuffer((__gm__ bfloat16_t*)b, tokens * HEADS);
    gGm.SetGlobalBuffer((__gm__ float*)g, tokens * HEADS);
    betaGm.SetGlobalBuffer((__gm__ bfloat16_t*)beta, tokens * HEADS);

    TPipe pipe;
    TBuf<TPosition::VECCALC> bfBuf, fpBuf, maskBuf;
    pipe.InitBuffer(bfBuf, (3 * CAPACITY + PITCH) * sizeof(bfloat16_t));
    pipe.InitBuffer(fpBuf, (5 * CAPACITY + 2 * LANES) * sizeof(float));
    pipe.InitBuffer(maskBuf, CAPACITY * sizeof(uint8_t));
    auto aIn = bfBuf.Get<bfloat16_t>();
    auto bIn = aIn[CAPACITY];
    auto betaOut = aIn[2 * CAPACITY];
    auto biasBf = aIn[3 * CAPACITY];
    auto x = fpBuf.Get<float>();
    auto z = x[CAPACITY];
    auto soft = x[2 * CAPACITY];
    auto gOut = x[3 * CAPACITY];
    auto ones = x[4 * CAPACITY];
    auto scale = x[5 * CAPACITY];
    auto shift = x[5 * CAPACITY + LANES];
    auto mask = maskBuf.Get<uint8_t>();

    // DataCopyPad rounds only the UB pitch. Each GM row is exactly 24 or 48 bytes.
    DataCopyPadExtParams<float> fpPad{true, 0, 4, 0.0f};
    DataCopyPadExtParams<bfloat16_t> bfPad{true, 0, 4, static_cast<bfloat16_t>(0)};
    DataCopyExtParams fpParams{1, HEADS * sizeof(float), 0, 0, 0};
    DataCopyExtParams bfParams{1, HEADS * sizeof(bfloat16_t), 0, 0, 0};
    DataCopyPad(scale, logGm, fpParams, fpPad);
    if (bias32 == 1) {
        biasFpGm.SetGlobalBuffer((__gm__ float*)bias, HEADS);
        DataCopyPad(shift, biasFpGm, fpParams, fpPad);
    } else {
        biasBfGm.SetGlobalBuffer((__gm__ bfloat16_t*)bias, HEADS);
        DataCopyPad(biasBf, biasBfGm, bfParams, bfPad);
    }
    GateFence<HardEvent::MTE2_V>();
    if (bias32 != 1) {
        Cast(shift, biasBf, RoundMode::CAST_NONE, PITCH);
    }
    Exp(scale, scale, PITCH);
    Duplicate(ones, 1.0f, static_cast<uint32_t>(tile) * PITCH);
    PipeBarrier<PIPE_V>();
    Muls(scale, scale, -1.0f, PITCH);
    PipeBarrier<PIPE_V>();
    for (uint32_t r = 1; r < GROUP_ROWS; ++r) {
        Muls(scale[r * PITCH], scale, 1.0f, PITCH);
        Muls(shift[r * PITCH], shift, 1.0f, PITCH);
    }
    PipeBarrier<PIPE_V>();

    // Reuse a single four-row vector of bias and -exp(A_log) for every group.
    BinaryRepeatParams broadcast{1, 1, 1, 8, 8, 0};
    for (uint64_t row = first; row < tokens; row += step) {
        const uint16_t n = static_cast<uint16_t>(tokens - row < tile ? tokens - row : tile);
        const uint8_t repeats = static_cast<uint8_t>((n + GROUP_ROWS - 1) / GROUP_ROWS);
        const uint32_t valid = n * PITCH;
        const uint32_t count = repeats * LANES;
        const uint64_t offset = row * HEADS;
        DataCopyExtParams inOutBf{n, HEADS * sizeof(bfloat16_t), 0, 0, 0};
        DataCopyExtParams outFp{n, HEADS * sizeof(float), 0, 0, 0};
        DataCopyPad(aIn, aGm[offset], inOutBf, bfPad);
        DataCopyPad(bIn, bGm[offset], inOutBf, bfPad);
        GateFence<HardEvent::MTE2_V>();
        if (valid < count) {
            // CompareScalar consumes complete vectors, even on a one-token decode.
            Duplicate(x[count - LANES], 0.0f, LANES);
            Duplicate(z[count - LANES], 0.0f, LANES);
            PipeBarrier<PIPE_V>();
        }
        Cast(x, aIn, RoundMode::CAST_NONE, valid);
        Cast(z, bIn, RoundMode::CAST_NONE, valid);
        PipeBarrier<PIPE_V>();
        Add(x, x, shift, LANES, repeats, broadcast);
        Muls(z, z, -1.0f, count);
        PipeBarrier<PIPE_V>();

        // Keep the release FP32 operation order. Above 20 select the original x.
        // Clamping only the discarded exponential avoids spurious overflow.
        Mins(soft, x, 20.0f, count);
        CompareScalar(mask, x, 20.0f, CMPMODE::LE, count);
        Exp(z, z, count);
        PipeBarrier<PIPE_V>();
        Exp(soft, soft, count);
        Adds(z, z, 1.0f, count);
        PipeBarrier<PIPE_V>();
        Adds(soft, soft, 1.0f, count);
        Div(z, ones, z, count);
        PipeBarrier<PIPE_V>();
        Ln(soft, soft, count);
        Cast(betaOut, z, RoundMode::CAST_RINT, valid);
        PipeBarrier<PIPE_V>();
        Select(gOut, mask, soft, x, SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
        PipeBarrier<PIPE_V>();
        Mul(gOut, gOut, scale, LANES, repeats, broadcast);
        GateFence<HardEvent::V_MTE3>();
        DataCopyPad(gGm[offset], gOut, outFp);
        DataCopyPad(betaGm[offset], betaOut, inOutBf);
        if (row + step < tokens) {
            GateFence<HardEvent::MTE3_MTE2>();
        }
    }
}
