# Source closure for split_qkv_rmsnorm_mrope. Only these device entries are linked.
sources=(ascend/bridge.cpp ascend/adapter.py ascend/qkv.cpp)
if [[ ${OP_INCLUDE_PREFILL:-0} == 1 ]]; then
    sources+=(fix/build_opp.sh fix/launch.cpp fix/qkv_opp.py fix/split_qkv_rmsnorm_mrope.cpp)
fi
compile_operator() {
    if [[ ${OP_INCLUDE_PREFILL:-0} == 1 ]]; then
        : "${Q38_OPS_SOURCE:?set the pinned ops-transformer repo for prefill}"
        "$py" -B fix/qkv_opp.py check-source "$Q38_OPS_SOURCE"
        bash fix/build_opp.sh "$B" "$I" "$py"
        local images=("$B"/opp/vendors/custom_transformer/op_impl/ai_core/tbe/kernel/ascend910b/split_qkv_rmsnorm_mrope/*.o)
        [[ ${#images[@]} == 1 ]]
        "$py" -B fix/qkv_opp.py embed "${images[0]}" >"$B/intermediate/image.cpp"
        bridge q38fix.so fix/launch.cpp "$B/intermediate/image.cpp"
    fi
    vector ascend/qkv.cpp obj/qkv.o q38_qkv
    bridge q38v17.so "-DOBJECT_PATH=\"$PWD/obj\"" ascend/bridge.cpp
}
