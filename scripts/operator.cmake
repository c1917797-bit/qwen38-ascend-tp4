find_program(BASH_PROGRAM bash REQUIRED)
set(op_dir "${CMAKE_CURRENT_SOURCE_DIR}")
set(build_root "${CMAKE_BINARY_DIR}/out" CACHE PATH "Fresh build base outside the checkout")
set(results_root "${CMAKE_BINARY_DIR}/results" CACHE PATH "Private result base")
set(run_env "${CMAKE_COMMAND}" -E env "OP_BUILD_ROOT=${build_root}" "OP_RESULTS=${results_root}")
set(receipt "${build_root}/${PROJECT_NAME}/artifacts.sha256")
add_custom_target(check_sources COMMAND "${BASH_PROGRAM}" "${op_dir}/build.sh" --check VERBATIM)
add_custom_command(OUTPUT "${receipt}"
    COMMAND ${run_env} "${BASH_PROGRAM}" "${op_dir}/build.sh"
    DEPENDS "${op_dir}/op_host/targets.sh" "${op_dir}/build.sh"
            "${op_dir}/../../common/model.sha256" "${op_dir}/../../scripts/toolchain.sh"
            "${op_dir}/../../scripts/build_op.sh"
    VERBATIM)
add_custom_target(build_op ALL DEPENDS "${receipt}")
foreach(mode example accuracy benchmark profile measure export)
    add_custom_target(${mode} COMMAND ${run_env} "${BASH_PROGRAM}" "${op_dir}/run.sh" "${mode}"
                      DEPENDS build_op USES_TERMINAL VERBATIM)
endforeach()
