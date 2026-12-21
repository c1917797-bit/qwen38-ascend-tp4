# Source closure for batch_memcpy. Only these device entries are linked.
sources=(ascend/bridge.cpp ascend/adapter.py ascend/memcpyb.cpp)
compile_operator() {
    vector ascend/memcpyb.cpp obj/memcpyb.o q38_memcpyb
    bridge q38v17.so "-DOBJECT_PATH=\"$PWD/obj\"" ascend/bridge.cpp
}
