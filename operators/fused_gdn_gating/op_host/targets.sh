# Source closure for fused_gdn_gating. Only these device entries are linked.
sources=(ascend/bridge.cpp ascend/adapter.py ascend/gating.cpp)
compile_operator() {
    vector ascend/gating.cpp obj/gating.o q38_gating
    bridge q38v17.so "-DOBJECT_PATH=\"$PWD/obj\"" ascend/bridge.cpp
}
