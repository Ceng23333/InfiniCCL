include_guard(GLOBAL)

function(infiniccl_collect_mars_hints output)
    set(_hints)
    if(DEFINED ENV{HPCC_PATH} AND NOT "$ENV{HPCC_PATH}" STREQUAL "")
        list(APPEND _hints "$ENV{HPCC_PATH}")
    endif()
    list(APPEND _hints /opt/hpcc-3.9.0 /opt/hpcc)
    list(REMOVE_DUPLICATES _hints)
    set(${output} "${_hints}" PARENT_SCOPE)
endfunction()

function(infiniccl_detect_mars output)
    infiniccl_collect_mars_hints(_hints)
    set(_found FALSE)
    foreach(_root IN LISTS _hints)
        if(EXISTS "${_root}/include/hcr/hc_runtime.h")
            set(_found TRUE)
            break()
        endif()
    endforeach()
    set(${output} ${_found} PARENT_SCOPE)
endfunction()

function(infiniccl_configure_mars)
    infiniccl_collect_mars_hints(_hints)
    set(_hpcc_path "")
    foreach(_root IN LISTS _hints)
        if(EXISTS "${_root}/include/hcr/hc_runtime.h")
            set(_hpcc_path "${_root}")
            break()
        endif()
    endforeach()

    if(NOT _hpcc_path)
        message(FATAL_ERROR
            "Mars (HPCC) support enabled but no HPCC root providing "
            "include/hcr/hc_runtime.h was found (hints: ${_hints}). "
            "Set HPCC_PATH or install HPCC under /opt/hpcc-3.9.0.")
    endif()

    message(STATUS "Mars (HPCC) root: ${_hpcc_path}")

    # cu-bridge first: its cuda_runtime.h / nccl.h compat shims must win over
    # any other include dir; the HPCC top-level include dir provides hcr/ and
    # hccl.h (pulled in by cu-bridge nccl.h).
    set(MARS_HPCC_PATH "${_hpcc_path}" PARENT_SCOPE)
    set(MARS_INCLUDE_DIRS
        "${_hpcc_path}/tools/cu-bridge/include"
        "${_hpcc_path}/include"
        "${_hpcc_path}/include/hcr"
        "${_hpcc_path}/include/common"
        PARENT_SCOPE)

    find_library(MARS_RUNTIME_LIB
        NAMES hcruntime
        HINTS "${_hpcc_path}/lib"
        REQUIRED)
    set(MARS_RUNTIME_LIB "${MARS_RUNTIME_LIB}" PARENT_SCOPE)
endfunction()
