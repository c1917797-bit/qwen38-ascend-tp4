# Source closure for split_qkv_rmsnorm_mrope. Only these device entries are linked.
sources=(ascend/bridge.cpp ascend/adapter.py ascend/qkv.cpp)
compile_operator() {
    vector ascend/qkv.cpp obj/qkv.o q38_qkv
    bridge q38v17.so "-DOBJECT_PATH=\"$PWD/obj\"" ascend/bridge.cpp
}
