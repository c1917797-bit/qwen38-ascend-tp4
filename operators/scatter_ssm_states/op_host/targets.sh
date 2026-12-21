# Source closure for scatter_ssm_states. Only these device entries are linked.
sources=(ascend/bridge.cpp ascend/adapter.py ascend/state_adapter.py ascend/state_v2.cpp)
compile_operator() {
    vector "$folder/op_kernel/scatter_ssm_states.cpp" obj/state.o q38_state
    bridge q38v17.so "-DOBJECT_PATH=\"$PWD/obj\"" ascend/bridge.cpp
}
