// Internal inference bridge. Called only by the shape-checked Python adapter.
#include <ATen/ATen.h>
#include <torch/library.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "acl/acl.h"
#include <array>
#include <unordered_map>
#include <fstream>
#include <vector>
#include <string>
#include <iterator>

namespace {
using T=at::Tensor;
static constexpr const char *names[]={"qkv","norm","state","gating","fused","l2","l2b","memcpy","memcpyb","headnorm"};
struct Binary {
    std::vector<char> image;
    aclrtBinHandle handle=nullptr;
    aclrtFuncHandle function=nullptr;
    explicit Binary(int id) {
        const auto nm=std::string(names[id]);
        std::ifstream source(std::string(OBJECT_PATH)+"/"+nm+".o",std::ios::binary);
        TORCH_CHECK(source.good(),"object missing ",nm);
        image.assign(std::istreambuf_iterator<char>(source),{});
        aclrtBinaryLoadOption option{};
        option.type=ACL_RT_BINARY_LOAD_OPT_MAGIC;
        option.value.magic=ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE;
        aclrtBinaryLoadOptions options{&option,1};
        auto rc=aclrtBinaryLoadFromData(image.data(),image.size(),&options,&handle);
        TORCH_CHECK(rc==ACL_SUCCESS && handle,"binary load ",nm," ",rc);
        rc=aclrtBinaryGetFunction(handle,("q38_"+nm).c_str(),&function);
        TORCH_CHECK(rc==ACL_SUCCESS && function,"kernel lookup ",nm," ",rc);
    }
};
static void submit(at::TensorList tensors,at::IntArrayRef values,int64_t id,int64_t blocks) {
    constexpr size_t nbuf[]={9,5,4,6,10,2,2,3,3,4};
    constexpr size_t nval[]={3,3,5,2,2,1,1,1,1,1};
    TORCH_CHECK(id>=0 && id<10 && blocks>0 && blocks<=32 && tensors.size()==nbuf[id] && values.size()==nval[id],"invalid launch");
    auto current=c10_npu::getCurrentNPUStream();
    auto stream=current.stream(false);
    std::array<uint64_t,12> args{};
    size_t i=0;
    for(const T &t:tensors) {
        TORCH_CHECK(t.device().type()==c10::DeviceType::PrivateUse1 && t.get_device()==current.device_index() && t.numel()>0,"expected NPU tensor");
        args[i++]=reinterpret_cast<uint64_t>(t.data_ptr());
    }
    for(auto val:values)args[i++]=static_cast<uint64_t>(val);
    auto enqueue=[keep=tensors.vec(),args,stream,id,blocks,i]()->int{
        aclrtContext ctx=nullptr;
        TORCH_CHECK(aclrtGetCurrentContext(&ctx)==ACL_SUCCESS && ctx,"no active NPU context");
        thread_local std::unordered_map<aclrtContext,std::unordered_map<int,Binary>> bins;
        auto& binary=bins[ctx].try_emplace(id,id).first->second;
        // The contiguous launch table is on the host. Runtime must stage it on device.
        auto host_args=args;
        auto rc=aclrtLaunchKernelWithHostArgs(binary.function,blocks,stream,nullptr,
                                             host_args.data(),i*sizeof(uint64_t),nullptr,0);
        TORCH_CHECK(rc==ACL_SUCCESS,"q38 launch ",names[id]," failed ",rc);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("Q38AscendC17",enqueue);
}
}
TORCH_LIBRARY(q38v17,m) { m.def("submit(Tensor(a!)[] buffers, int[] scalars, int id, int blocks) -> ()"); }
TORCH_LIBRARY_IMPL(q38v17,PrivateUse1,m) { m.impl("submit",TORCH_FN(submit)); }
