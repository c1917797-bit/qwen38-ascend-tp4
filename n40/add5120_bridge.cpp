// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "acl/acl.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <unordered_map>
#include <vector>

namespace {
using T = at::Tensor;
struct Binary {
    std::vector<char> image;
    aclrtBinHandle handle = nullptr;
    aclrtFuncHandle function = nullptr;
    Binary() {
        std::ifstream source(Q38_ADD_OBJECT, std::ios::binary);
        TORCH_CHECK(source.good(), "no q38_add5120.o");
        image.assign(std::istreambuf_iterator<char>(source), {});
        aclrtBinaryLoadOption option{};
        option.type = ACL_RT_BINARY_LOAD_OPT_MAGIC;
        option.value.magic = ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE;
        aclrtBinaryLoadOptions options{&option, 1};
        auto rc = aclrtBinaryLoadFromData(image.data(), image.size(), &options, &handle);
        TORCH_CHECK(rc == ACL_SUCCESS && handle, "load q38_add5120 ", rc);
        rc = aclrtBinaryGetFunction(handle, "q38_add5120", &function);
        TORCH_CHECK(rc == ACL_SUCCESS && function, "lookup q38_add5120 ", rc);
    }
};
void run(const T& a, const T& b, const T& gamma, const T& y, const T& r,
         int64_t mode, double eps) {
    auto current = c10_npu::getCurrentNPUStream();
    TORCH_CHECK(mode >= 0 && mode <= 7 && eps > 0 && eps < 1 && std::isfinite(eps),
                "bad mode/epsilon");
    TORCH_CHECK(a.dim()==2 && a.size(1)==5120 && a.size(0)>0 && a.size(0)<=8064,
                "invalid projection");
    std::array<T, 5> keep{a,b,gamma,y,r};
    std::array<uint64_t,8> args{};
    for (size_t i=0; i<keep.size(); ++i) {
        const auto& t=keep[i];
        TORCH_CHECK(t.device().type()==c10::DeviceType::PrivateUse1 &&
                    t.get_device()==current.device_index() && t.is_contiguous() &&
                    t.scalar_type()==at::kBFloat16, "expected contiguous BF16 on current NPU");
        TORCH_CHECK(i==2 ? (t.dim()==1 && t.numel()==5120) : (t.sizes()==a.sizes()),
                    "bad shape");
        args[i]=reinterpret_cast<uint64_t>(t.data_ptr());
        TORCH_CHECK(args[i]%32==0, "unaligned data");
        if (i>=3) {
            for (size_t j=0; j<i; ++j) {
                TORCH_CHECK(args[i]+t.numel()*2<=args[j] ||
                            args[j]+keep[j].numel()*2<=args[i], "overlapping output");
            }
        }
    }
    args[5]=a.size(0);
    args[6]=mode;
    auto epsilon=static_cast<float>(eps);
    std::memcpy(&args[7], &epsilon, sizeof(epsilon));
    auto enqueue=[keep,args,stream=current.stream(false)]() -> int {
        aclrtContext ctx=nullptr;
        TORCH_CHECK(aclrtGetCurrentContext(&ctx)==ACL_SUCCESS && ctx, "no NPU context");
        thread_local std::unordered_map<aclrtContext,Binary> images;
        auto& binary=images.try_emplace(ctx).first->second;
        auto params=args;
        auto blocks=static_cast<uint32_t>(std::min<uint64_t>(40,(args[5]+1)/2));
        auto rc=aclrtLaunchKernelWithHostArgs(binary.function, blocks, stream, nullptr,
                                              params.data(), sizeof(params), nullptr, 0);
        TORCH_CHECK(rc==ACL_SUCCESS, "q38_add5120 launch ", rc);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("Q38Ahead5120",enqueue);
}
} // namespace
TORCH_LIBRARY(q38wide5120,m) {
    m.def("run(Tensor a, Tensor b, Tensor gamma, Tensor(a!) y, Tensor(b!) residual, int mode, float eps) -> ()");
}
TORCH_LIBRARY_IMPL(q38wide5120,PrivateUse1,m) { m.impl("run",TORCH_FN(run)); }
