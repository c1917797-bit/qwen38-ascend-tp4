// SPDX-License-Identifier: Apache-2.0
// Inference-only GDN replay input update. All copies are checked before enqueue.
#include <ATen/ATen.h>
#include <torch/library.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "acl/acl.h"
#include <array>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
constexpr size_t PAIRS = 12;
constexpr uint32_t CAPACITY = 32768;
constexpr uint32_t AIVS = 32;

struct Binary {
    std::vector<char> image;
    aclrtBinHandle handle = nullptr;
    aclrtFuncHandle function = nullptr;
    Binary() {
        std::ifstream source(std::string(OBJECT_PATH) + "/bind.o", std::ios::binary);
        TORCH_CHECK(source.good(), "q38_bind object missing");
        image.assign(std::istreambuf_iterator<char>(source), {});
        aclrtBinaryLoadOption option{};
        option.type = ACL_RT_BINARY_LOAD_OPT_MAGIC;
        option.value.magic = ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE;
        aclrtBinaryLoadOptions options{&option, 1};
        auto rc = aclrtBinaryLoadFromData(image.data(), image.size(), &options, &handle);
        TORCH_CHECK(rc == ACL_SUCCESS && handle, "q38_bind binary load failed ", rc);
        rc = aclrtBinaryGetFunction(handle, "q38_bind", &function);
        TORCH_CHECK(rc == ACL_SUCCESS && function, "q38_bind kernel lookup failed ", rc);
    }
};

struct Launch {
    // Word 0 is the per-core chunk size. Then 12 (src, dst, descriptor) triples.
    std::array<uint64_t, 1 + 3 * PAIRS> args{};
    std::array<at::Tensor, 2 * PAIRS> keep;
};

struct Copy {
    uint64_t from, to, bytes, span;
    uint64_t width, rows, gap;
};

bool overlaps(uint64_t a, uint64_t n, uint64_t b, uint64_t m) {
    return a < b + m && b < a + n;
}

bool describe(const at::Tensor &src, const at::Tensor &dst, Copy &out) {
    if (src.layout() != at::kStrided || dst.layout() != at::kStrided ||
        !dst.is_contiguous() || src.is_conj() || src.is_neg() ||
        dst.is_conj() || dst.is_neg() || src.is_quantized() ||
        src.requires_grad() || dst.requires_grad()) {
        return false;
    }
    const uint64_t item = src.element_size();
    const uint64_t bytes = src.numel() * item;
    if (bytes > CAPACITY * AIVS) return false;
    const uint64_t from = reinterpret_cast<uint64_t>(src.data_ptr());
    const uint64_t to = reinterpret_cast<uint64_t>(dst.data_ptr());
    out = {from, to, bytes, bytes, bytes, 0, 0};
    if (src.is_contiguous()) return true;

    // A sliced metadata column or a dense row with gaps between rows.
    // One core gathers all rows. No materialized contiguous device temporary.
    int64_t inner = 1;
    for (int64_t j = src.dim() - 1; j >= 0; --j) {
        if (src.size(j) == 1) continue;
        if (src.stride(j) == inner) {
            inner *= src.size(j);
            continue;
        }
        if (src.stride(j) <= inner || src.size(j) * inner != src.numel()) return false;
        out.width = inner * item;
        out.rows = src.size(j);
        out.gap = (src.stride(j) - inner) * item;
        if (out.rows > 255 || out.gap >= (1ULL << 26) ||
            out.rows * ((out.width + 31) & ~31ULL) > CAPACITY) return false;
        out.span = bytes + (out.rows - 1) * out.gap;
        return true;
    }
    return false;
}

bool bind_inputs(at::TensorList src, at::TensorList dst) {
    TORCH_CHECK(src.size() == dst.size(), "q38_bind requires paired lists");
    for (size_t i = 0; i < src.size(); ++i) {
        TORCH_CHECK(src[i].sizes().equals(dst[i].sizes()) &&
                    src[i].scalar_type() == dst[i].scalar_type() &&
                    src[i].device() == dst[i].device(), "q38_bind changed input at index ", i);
    }
    if (src.empty()) return true;
    if (src.size() > PAIRS || src[0].device().type() != c10::DeviceType::PrivateUse1) {
        return false;
    }
    auto current = c10_npu::getCurrentNPUStream();
    std::array<Copy, PAIRS> plan;
    size_t count = 0;
    for (size_t i = 0; i < src.size(); ++i) {
        if (src[i].device() != src[0].device() || src[i].get_device() != current.device_index()) {
            return false;
        }
        if (src[i].numel() == 0) continue;
        auto &p = plan[count];
        if (!describe(src[i], dst[i], p)) return false;
        // The original loop is ordered. Do not parallelize overlapping writes
        // or a read after another pair's write. Repeated reads are legal.
        if (overlaps(p.to, p.bytes, p.from, p.span)) return false;
        for (size_t j = 0; j < count; ++j) {
            const auto &q = plan[j];
            if (overlaps(p.to, p.bytes, q.to, q.bytes) ||
                overlaps(p.to, p.bytes, q.from, q.span) ||
                overlaps(q.to, q.bytes, p.from, p.span)) return false;
        }
        ++count;
    }
    if (!count) return true;
    auto launch = std::make_shared<Launch>();
    auto &args = launch->args;
    uint32_t blocks = 0;
    // Reserve one AIV per small tensor, then scale dense chunks to fit 32 AIVs.
    for (uint32_t chunk = 2048; chunk <= CAPACITY; chunk *= 2) {
        blocks = 0;
        args[0] = chunk;
        for (size_t i = 0; i < count; ++i) {
            const auto &p = plan[i];
            blocks += p.rows ? 1 : (p.bytes + chunk - 1) / chunk;
            if (blocks > AIVS) break;
            args[1 + 3 * i] = p.from;
            args[2 + 3 * i] = p.to;
            // 6 bits end block, 26 gap, 8 row count (0=dense), 24 width.
            args[3 + 3 * i] = (uint64_t(blocks) << 58) | (p.gap << 32) |
                             (p.rows << 24) | p.width;
        }
        if (blocks <= AIVS) break;
    }
    if (blocks > AIVS) return false;
    for (size_t i = 0; i < src.size(); ++i) {
        launch->keep[2 * i] = src[i];
        launch->keep[2 * i + 1] = dst[i];
    }
    auto enqueue = [launch, stream = current.stream(false), blocks]() -> int {
        aclrtContext ctx = nullptr;
        TORCH_CHECK(aclrtGetCurrentContext(&ctx) == ACL_SUCCESS && ctx, "no active NPU context");
        thread_local std::unordered_map<aclrtContext, Binary> bins;
        auto &binary = bins.try_emplace(ctx).first->second;
        auto rc = aclrtLaunchKernelWithHostArgs(binary.function, blocks, stream, nullptr,
            launch->args.data(), launch->args.size() * sizeof(uint64_t), nullptr, 0);
        TORCH_CHECK(rc == ACL_SUCCESS, "q38_bind launch failed ", rc);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("Q38Bind18", enqueue);
    return true;
}
} // namespace

TORCH_LIBRARY_FRAGMENT(q38v18, m) {
    m.def("bind(Tensor[] src, Tensor(a!)[] dst) -> bool");
}
TORCH_LIBRARY_IMPL(q38v18, PrivateUse1, m) {
    m.impl("bind", TORCH_FN(bind_inputs));
}
TORCH_LIBRARY_IMPL(q38v18, CPU, m) {
    m.impl("bind", TORCH_FN(bind_inputs));
}
