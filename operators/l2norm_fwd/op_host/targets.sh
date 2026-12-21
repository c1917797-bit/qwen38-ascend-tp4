# Source closure for l2norm_fwd. Only these device entries are linked.
sources=(ascend/bridge.cpp ascend/adapter.py ascend/l2.cpp ascend/l2b.cpp ascend/norm_tiled.cpp)
compile_operator() {
    vector ascend/l2.cpp obj/l2.o q38_l2
    vector ascend/l2b.cpp obj/l2b.o q38_l2b
    vector ascend/norm_tiled.cpp obj/norm.o q38_norm
    bridge q38v17.so "-DOBJECT_PATH=\"$PWD/obj\"" ascend/bridge.cpp
}
