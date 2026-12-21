/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Adapted from ops-transformer experimental/attention/group_memcpy.
// q38_state v2. The ABI expresses both strides in bytes, independently of dtype.
// SSM rows are partitioned across AIVs. Other copies keep one owner per row.
#include "kernel_operator.h"

using namespace AscendC;

namespace {
// 16 full tiles per FP32 SSM row. A BF16 convolution row fits in one tile.
constexpr uint32_t TILE_BYTES = 48U * 1024U;
constexpr uint32_t DMA_ALIGN = 32U;
constexpr uint32_t SSM_ELEMENTS = 12U * 128U * 128U;
constexpr uint32_t SSM_BYTES = SSM_ELEMENTS * sizeof(float);
constexpr uint32_t UNIT = 64U;
constexpr uint32_t ROW_UNITS = SSM_ELEMENTS / UNIT;
constexpr uint32_t CAST_TILE = TILE_BYTES / sizeof(float);
static_assert(SSM_ELEMENTS % UNIT == 0 && CAST_TILE % UNIT == 0);
static_assert((UNIT * sizeof(bfloat16_t)) % DMA_ALIGN == 0);

class StateCopies {
public:
    __aicore__ inline void Init(uint64_t kind)
    {
        // Only one set of buffers is allocated. Each mode uses 144 KiB of UB.
        if (kind == 3 || kind == 4) {
            const uint32_t inBytes = kind == 3 ? sizeof(float) : sizeof(bfloat16_t);
            const uint32_t outBytes = kind == 3 ? sizeof(bfloat16_t) : sizeof(float);
            pipe_.InitBuffer(castIn_, 2, CAST_TILE * inBytes);
            pipe_.InitBuffer(castOut_, 2, CAST_TILE * outBytes);
        } else {
            pipe_.InitBuffer(queue_, 2, TILE_BYTES);
            pipe_.InitBuffer(zeroBuf_, TILE_BYTES);
        }
    }

    template <class In, class Out, RoundMode mode>
    __aicore__ inline void Convert(GM_ADDR src, GM_ADDR dst, uint32_t elements)
    {
        GlobalTensor<In> in;
        GlobalTensor<Out> out;
        in.SetGlobalBuffer(reinterpret_cast<__gm__ In*>(src), elements);
        out.SetGlobalBuffer(reinterpret_cast<__gm__ Out*>(dst), elements);
        for (uint32_t off = 0; off < elements; off += CAST_TILE) {
            const uint32_t left = elements - off;
            const uint32_t n = left < CAST_TILE ? left : CAST_TILE;
            auto inTile = castIn_.AllocTensor<In>();
            DataCopy(inTile, in[off], n);
            castIn_.EnQue(inTile);
            auto ready = castIn_.DeQue<In>();
            auto converted = castOut_.AllocTensor<Out>();
            Cast(converted, ready, mode, n);
            castOut_.EnQue(converted);
            castIn_.FreeTensor(ready);
            auto result = castOut_.DeQue<Out>();
            DataCopy(out[off], result, n);
            castOut_.FreeTensor(result);
        }
    }

    __aicore__ inline void ZeroBf16(GM_ADDR dst, uint32_t elements)
    {
        // Disabled gather. The bit pattern of positive BF16 zero is 0x0000.
        GlobalTensor<int16_t> out;
        out.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t*>(dst), elements);
        for (uint32_t off = 0; off < elements; off += CAST_TILE) {
            const uint32_t left = elements - off;
            const uint32_t n = left < CAST_TILE ? left : CAST_TILE;
            auto zeros = castOut_.AllocTensor<int16_t>();
            Duplicate(zeros, static_cast<int16_t>(0), n);
            castOut_.EnQue(zeros);
            auto ready = castOut_.DeQue<int16_t>();
            DataCopy(out[off], ready, n);
            castOut_.FreeTensor(ready);
        }
    }

    __aicore__ inline void Ssm(GM_ADDR src, GM_ADDR dst, GM_ADDR ids, GM_ADDR flags,
                               uint64_t batch, uint64_t srcStrideBytes, uint64_t dstStrideBytes,
                               uint64_t kind, uint64_t block, uint64_t blocks)
    {
        // Partition the flattened logical batch, then split at physical row boundaries.
        // On 32 AIVs, BS1/31/32 give 6144/190464/196608 elements per core.
        const uint64_t total = batch * ROW_UNITS;
        const uint64_t end = (block + 1) * total / blocks;
        uint64_t cursor = block * total / blocks;
        auto indices = reinterpret_cast<__gm__ int32_t*>(ids);
        const bool gather = kind == 0 || kind == 3;
        while (cursor < end) {
            const uint64_t row = cursor / ROW_UNITS;
            const uint64_t rowStart = row * ROW_UNITS;
            const uint64_t rowEnd = rowStart + ROW_UNITS;
            const uint64_t next = end < rowEnd ? end : rowEnd;
            const uint32_t offset = static_cast<uint32_t>(cursor - rowStart) * UNIT;
            const uint32_t count = static_cast<uint32_t>(next - cursor) * UNIT;
            cursor = next;
            // Do not fetch a sentinel slot, or form its address, when disabled.
            if (gather && flags[row] == 0) {
                GM_ADDR output = dst + row * dstStrideBytes;
                if (kind == 3) {
                    ZeroBf16(output + offset * sizeof(bfloat16_t), count);
                } else {
                    Zero(output + offset * sizeof(float), count * sizeof(float));
                }
                continue;
            }
            const uint64_t slot = static_cast<uint64_t>(indices[row]);
            GM_ADDR from = src + (gather ? slot : row) * srcStrideBytes;
            GM_ADDR to = dst + (gather ? row : slot) * dstStrideBytes;
            if (kind == 3) {
                Convert<float, bfloat16_t, RoundMode::CAST_RINT>(
                    from + offset * sizeof(float), to + offset * sizeof(bfloat16_t), count);
            } else if (kind == 4) {
                Convert<bfloat16_t, float, RoundMode::CAST_NONE>(
                    from + offset * sizeof(bfloat16_t), to + offset * sizeof(float), count);
            } else {
                Copy(from + offset * sizeof(float), to + offset * sizeof(float), count * sizeof(float), true);
            }
        }
    }

    __aicore__ inline void Copy(GM_ADDR src, GM_ADDR dst, uint64_t bytes, bool aligned)
    {
        GlobalTensor<uint8_t> in, out;
        in.SetGlobalBuffer(src, bytes);
        out.SetGlobalBuffer(dst, bytes);
        for (uint64_t offset = 0; offset < bytes; offset += TILE_BYTES) {
            const uint64_t left = bytes - offset;
            const uint32_t n = static_cast<uint32_t>(left < TILE_BYTES ? left : TILE_BYTES);
            auto tile = queue_.AllocTensor<uint8_t>();
            DataCopyExtParams params{1, n, 0, 0, 0};
            if (aligned) {
                DataCopy(tile, in[offset], n);
            } else {
                // Only the UB side is rounded. The GM transfers use the exact byte count.
                const uint8_t pad = static_cast<uint8_t>((DMA_ALIGN - n % DMA_ALIGN) % DMA_ALIGN);
                DataCopyPadExtParams<uint8_t> padding{true, 0, pad, 0};
                DataCopyPad(tile, in[offset], params, padding);
            }
            queue_.EnQue(tile);
            auto ready = queue_.DeQue<uint8_t>();
            if (aligned) {
                DataCopy(out[offset], ready, n);
            } else {
                DataCopyPad(out[offset], ready, params);
            }
            queue_.FreeTensor(ready);
        }
    }

    __aicore__ inline void Zero(GM_ADDR dst, uint64_t bytes)
    {
        // Keep this tile separate from both DMA buffers, immutable after its first fill.
        auto zeros = zeroBuf_.Get<uint8_t>();
        if (!zeroReady_) {
            Duplicate(zeros.ReinterpretCast<int16_t>(), static_cast<int16_t>(0), TILE_BYTES / 2);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            zeroReady_ = true;
        }
        GlobalTensor<uint8_t> out;
        out.SetGlobalBuffer(dst, bytes);
        for (uint64_t offset = 0; offset < bytes; offset += TILE_BYTES) {
            const uint64_t left = bytes - offset;
            DataCopy(out[offset], zeros, static_cast<uint32_t>(left < TILE_BYTES ? left : TILE_BYTES));
        }
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, 2> castIn_;
    TQue<QuePosition::VECOUT, 2> castOut_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 2> queue_;
    TBuf<TPosition::VECCALC> zeroBuf_;
    bool zeroReady_ = false;
};
} // namespace

extern "C" __global__ __aicore__ void q38_state(
    GM_ADDR src, GM_ADDR dst, GM_ADDR ids, GM_ADDR flags,
    uint64_t rowBytes, uint64_t batch, uint64_t srcStrideBytes, uint64_t dstStrideBytes, uint64_t kind)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint64_t first = GetBlockIdx();
    const uint64_t blocks = GetBlockNum();
    const bool ssm = kind != 2 && rowBytes == SSM_BYTES;
    if (batch == 0 || kind > 4 || (kind >= 3 && !ssm) || (!ssm && first >= batch)) {
        return;
    }
    StateCopies op;
    op.Init(kind);
    if (ssm) {
        op.Ssm(src, dst, ids, flags, batch, srcStrideBytes, dstStrideBytes, kind, first, blocks);
        return;
    }
    auto indices = reinterpret_cast<__gm__ int32_t*>(ids);
    for (uint64_t task = first; task < batch; task += blocks) {
        if (kind == 2) {
            // src/dst are GM tables of uint64_t addresses, ids is the int32 byte count.
            const int32_t length = indices[task];
            if (length <= 0) {
                continue;
            }
            const uint64_t from = reinterpret_cast<__gm__ uint64_t*>(src)[task];
            const uint64_t to = reinterpret_cast<__gm__ uint64_t*>(dst)[task];
            const uint64_t bytes = static_cast<uint64_t>(length);
            const bool aligned = ((from | to | bytes) & (DMA_ALIGN - 1)) == 0;
            op.Copy(reinterpret_cast<GM_ADDR>(from), reinterpret_cast<GM_ADDR>(to), bytes, aligned);
        } else if (kind == 0) {
            GM_ADDR output = dst + task * dstStrideBytes;
            if (flags[task] == 0) {
                op.Zero(output, rowBytes);
            } else {
                // Disabled entries may have a sentinel index. Only read an enabled ID.
                const uint64_t slot = static_cast<uint64_t>(indices[task]);
                op.Copy(src + slot * srcStrideBytes, output, rowBytes, true);
            }
        } else {
            const uint64_t slot = static_cast<uint64_t>(indices[task]);
            op.Copy(src + task * srcStrideBytes, dst + slot * dstStrideBytes, rowBytes, true);
        }
    }
}
