# Two rows per block, combining the residual update and RMSNorm.
sources=(norm30/q38_pair30.cpp norm30/add5120.py norm30/add5120_bridge.cpp)
compile_operator() {
    vector norm30/q38_pair30.cpp norm30/q38_pair30.o q38_pair30
    bridge norm30/q38_pair30.so "-DQ38_PAIR30_OBJECT=\"$PWD/norm30/q38_pair30.o\"" norm30/add5120_bridge.cpp
}
