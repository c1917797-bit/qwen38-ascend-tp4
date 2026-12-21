// Eager Qwen3.8 TP4 launch using the private seven-block AIV binary.
#include <ATen/ATen.h>
#include <torch/library.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "acl/acl.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <unordered_map>

namespace q38fix {
// The build verifies the seven-block object and embeds those exact bytes.
extern const unsigned char image[];
extern const std::size_t imageSize;

namespace {
using T = at::Tensor;
constexpr char kernelName[] =
    "SplitQkvRmsnormMrope_564701d84b8b3c8e7ef0f63c6111b9ab_0";

// Original tiling data has nine 32-bit fields. opParaSize is 48 bytes.
struct Tiling {
    uint32_t tokens, qHeads, kvHeads, blocks;
    float eps;
    uint32_t hasQBias, hasKBias, hasGate, interleaved;
    uint32_t padding[3];
};
struct Args {
    void *qkv, *qw, *kw, *cs, *qb, *kb;
    void *q, *k, *v, *gate, *workspace, *tiling;
    Tiling data;
};
static_assert(sizeof(Tiling) == 48 && offsetof(Tiling, padding) == 36);
static_assert(offsetof(Args, tiling) == 88 && offsetof(Args, data) == 96 && sizeof(Args) == 144);

struct Kernel {
    aclrtBinHandle binary = nullptr;
    aclrtFuncHandle function = nullptr;
    uint32_t cores = 0;
    explicit Kernel(int32_t device) {
        int64_t count = 0;
        auto rc = aclrtGetDeviceInfo(device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &count);
        TORCH_CHECK(rc == ACL_SUCCESS && count > 0 && count <= UINT32_MAX,
                    "q38fix: invalid AIV count ", count, " on device ", device, ", status ", rc);
        cores = static_cast<uint32_t>(count);
        aclrtBinaryLoadOption option{};
        option.type = ACL_RT_BINARY_LOAD_OPT_MAGIC;
        option.value.magic = ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE;
        aclrtBinaryLoadOptions options{&option, 1};
        rc = aclrtBinaryLoadFromData(image, imageSize, &options, &binary);
        TORCH_CHECK(rc == ACL_SUCCESS && binary, "q38fix: binary load failed: ", rc);
        rc = aclrtBinaryGetFunction(binary, kernelName, &function);
        if (rc != ACL_SUCCESS || !function) {
            aclrtBinaryUnLoad(binary);
            TORCH_CHECK(false, "q38fix: kernel lookup failed: ", kernelName, ", status ", rc);
        }
    }
};

const Kernel& currentKernel(int32_t device) {
    aclrtContext context = nullptr;
    auto rc = aclrtGetCurrentContext(&context);
    TORCH_CHECK(rc == ACL_SUCCESS && context, "q38fix: no current ACL context: ", rc);
    // Keep handles alive for the lifetime of the worker context. Unloading from
    // a thread destructor could race outstanding asynchronous stream work.
    thread_local std::unordered_map<aclrtContext, Kernel> cache;
    return cache.try_emplace(context, device).first->second;
}

std::tuple<T,T,T,T> fused(const T& packed, const T& qw, const T& kw, const T& cs) {
    TORCH_CHECK(packed.dim() == 2 && packed.size(1) == 3584 &&
                packed.size(0) >= 1 && packed.size(0) <= 8064, "expected [1..8064,3584]");
    const auto n = packed.size(0);
    TORCH_CHECK(qw.dim() == 1 && kw.dim() == 1 && qw.numel() == 256 && kw.numel() == 256,
                "expected two [256] norm weights");
    TORCH_CHECK(cs.dim() == 3 && cs.size(0) == 3 && cs.size(1) == n && cs.size(2) == 64,
                "expected [3,T,64] rotary input");
    for (const T* t : {&packed, &qw, &kw, &cs}) {
        TORCH_CHECK(t->device().type() == c10::DeviceType::PrivateUse1 &&
                    t->device() == packed.device() && t->scalar_type() == at::kBFloat16 &&
                    t->is_contiguous(), "expected contiguous BF16 on a single NPU");
    }
    const auto current = c10_npu::getCurrentNPUStream();
    const auto device = packed.get_device();
    TORCH_CHECK(current.device_index() == device, "q38fix: input must be on the current NPU");
    const auto stream = current.stream(false);
    const auto options = packed.options();
    // A single new backing store per call, four disjoint contiguous, aligned slices.
    // Inference only. Queued work holds all four views through launch.
    T storage=at::empty({n*3584}, options);
    auto slice = [&](int64_t start, int64_t width) {
        return storage.as_strided({n,width},{width,1},n*start);
    };
    T q=slice(0,1536), k=slice(1536,256), v=slice(1792,256), gate=slice(2048,1536);
    // Capture tensors by value through the torch-npu queue. The two missing
    // biases still consume pointer slots in the gen_placeholder kernel ABI.
    auto enqueue = [packed,qw,kw,cs,q,k,v,gate,n,device,stream]() -> int {
        const auto& kernel = currentKernel(device);
        const uint32_t tokens = static_cast<uint32_t>(n);
        const uint32_t blocks = (tokens == 1 && kernel.cores >= 7) ? 7u : std::min(tokens, kernel.cores);
        Args args{packed.data_ptr(), qw.data_ptr(), kw.data_ptr(), cs.data_ptr(), nullptr, nullptr,
                  q.data_ptr(), k.data_ptr(), v.data_ptr(), gate.data_ptr(), nullptr, nullptr,
                  {tokens, 6, 1, blocks, 1.0e-6f, 0, 0, 1, 1, {0,0,0}}};
        aclrtPlaceHolderInfo patch{offsetof(Args, tiling), offsetof(Args, data)};
        auto rc = aclrtLaunchKernelWithHostArgs(kernel.function, blocks, stream, nullptr,
                                                &args, sizeof(args), &patch, 1);
        TORCH_CHECK(rc == ACL_SUCCESS, "q38fix: launch failed: ", rc, ", T=", tokens);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("Q38FixSplitQkvRmsnormMrope", enqueue);
    return {q,k,v,gate};
}
} // namespace
} // namespace q38fix

TORCH_LIBRARY(q38fix, m) {
    m.def("fused(Tensor packed, Tensor qw, Tensor kw, Tensor cs) -> (Tensor, Tensor, Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(q38fix, PrivateUse1, m) {
    m.impl("fused", TORCH_FN(q38fix::fused));
}
