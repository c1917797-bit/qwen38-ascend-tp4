# Source closure for layer_norm_fwd. Only these device entries are linked.
sources=(ascend/bridge.cpp ascend/adapter.py ascend/norm_tiled.cpp)
compile_operator() {
    vector ascend/norm_tiled.cpp obj/norm.o q38_norm
    bridge q38v17.so "-DOBJECT_PATH=\"$PWD/obj\"" ascend/bridge.cpp
}
