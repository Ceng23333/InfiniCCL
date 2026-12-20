include_guard(GLOBAL)

function(_infiniccl_find_nccl prefix required include_output library_output definitions_output)
    set(_hints)
    set(_header_names nccl.h)
    set(_library_names nccl)
    set(_include_suffixes include)
    set(_library_suffixes lib lib64)
    set(_definitions)

    if(WITH_THEAD)
        if(_THEAD_CUDA_HINTS)
            set(_hints ${_THEAD_CUDA_HINTS})
        else()
            infiniccl_collect_thead_hints(_hints)
        endif()
        list(APPEND _include_suffixes targets/x86_64-linux/include)
        list(APPEND _library_suffixes targets/x86_64-linux/lib)
        message(STATUS "T-Head detected. Searching for NCCL in ${_hints}")
    elseif(WITH_ILUVATAR)
        set(_hints /usr/local/corex)
        message(STATUS "Iluvatar detected. Searching for NCCL in ${_hints}")
    elseif(WITH_HYGON)
        infiniccl_collect_hygon_hints(_hints)
        if(HYGON_DTK_ROOT)
            list(PREPEND _hints "${HYGON_DTK_ROOT}")
        endif()
        set(_roots ${_hints})
        foreach(_root IN LISTS _roots)
            list(APPEND _hints "${_root}/rccl")
        endforeach()
        set(_header_names rccl/rccl.h rccl.h)
        set(_library_names rccl)
        set(_definitions INFINI_CCL_USE_RCCL)
        list(APPEND _library_suffixes rccl/lib)
        message(STATUS "Hygon detected. Searching for NCCL-compatible RCCL in ${_hints}")
    elseif(WITH_MARS)
        # HPCC ships an NCCL-compat cu-bridge header (nccl.h typedef'ing
        # nccl* to hccl* and linking libhccl.so).
        infiniccl_collect_mars_hints(_hints)
        set(_header_names nccl.h)
        set(_library_names hccl)
        list(APPEND _include_suffixes tools/cu-bridge/include)
        message(STATUS "Mars detected. Searching for HPCC NCCL-compatible hccl in ${_hints}")
    endif()
    list(REMOVE_DUPLICATES _hints)

    set(_include_var "${prefix}_INC")
    set(_library_var "${prefix}_LIB")
    if(required)
        find_path(${_include_var} NAMES ${_header_names}
            HINTS ${_hints}
            PATH_SUFFIXES ${_include_suffixes}
            REQUIRED)
        find_library(${_library_var} NAMES ${_library_names}
            HINTS ${_hints}
            PATH_SUFFIXES ${_library_suffixes}
            REQUIRED)
    else()
        find_path(${_include_var} NAMES ${_header_names}
            HINTS ${_hints}
            PATH_SUFFIXES ${_include_suffixes}
            QUIET)
        find_library(${_library_var} NAMES ${_library_names}
            HINTS ${_hints}
            PATH_SUFFIXES ${_library_suffixes}
            QUIET)
    endif()

    set(${include_output} "${${_include_var}}" PARENT_SCOPE)
    set(${library_output} "${${_library_var}}" PARENT_SCOPE)
    set(${definitions_output} "${_definitions}" PARENT_SCOPE)
endfunction()

function(infiniccl_probe_nccl output)
    _infiniccl_find_nccl(_INFINICCL_AUTO_NCCL FALSE _include _library _definitions)
    if(_include AND _library)
        set(${output} TRUE PARENT_SCOPE)
    else()
        set(${output} FALSE PARENT_SCOPE)
    endif()
endfunction()

function(infiniccl_configure_nccl include_output library_output definitions_output)
    if(NOT WITH_NVIDIA AND NOT WITH_THEAD AND NOT WITH_ILUVATAR AND NOT WITH_HYGON AND NOT WITH_MARS)
        message(FATAL_ERROR
            "NCCL backend requires NVIDIA, T-Head, Iluvatar, Hygon, or Mars GPU support. "
            "Please enable `WITH_NVIDIA`, `WITH_THEAD`, `WITH_ILUVATAR`, `WITH_HYGON`, or `WITH_MARS`.")
    endif()

    _infiniccl_find_nccl(_INFINICCL_NCCL TRUE _include _library _definitions)

    # Mars: the cu-bridge cuda-compat shims reference symbols provided by
    # HPCC's libruntime_cu.so, so link it alongside libhccl.
    if(WITH_MARS)
        find_library(_INFINICCL_MARS_CU_LIB
            NAMES runtime_cu
            HINTS ${MARS_HPCC_PATH}/lib
            REQUIRED)
        list(APPEND _library "${_INFINICCL_MARS_CU_LIB}")
    endif()

    # Mars: the capability probes compile cu-bridge nccl.h, which
    # `#include "hccl.h"` (resolved from the HPCC top-level include dir) and
    # the cuda_runtime.h compat shims (resolved from the cu-bridge include
    # dir, already carried by `_include`).
    set(_extra_capability_includes)
    if(WITH_MARS)
        list(APPEND _extra_capability_includes ${MARS_INCLUDE_DIRS})
    endif()

    set(_api_operations
        "AllToAll|ncclAlltoAll(nullptr, nullptr, 0, ncclFloat32, nullptr, nullptr)|ncclAllToAll(nullptr, nullptr, 0, ncclFloat32, nullptr, nullptr)"
        "Scatter|ncclScatter(nullptr, nullptr, 0, ncclFloat32, 0, nullptr, nullptr)"
        "Gather|ncclGather(nullptr, nullptr, 0, ncclFloat32, 0, nullptr, nullptr)"
    )
    infiniccl_configure_ccl_capabilities(
        PROVIDER nccl
        HEADER "backends/ccl/nccl/compat.h"
        OPS ${_api_operations}
        INCLUDES "${PROJECT_SOURCE_DIR}/src" "${_include}"
                 ${CUDAToolkit_INCLUDE_DIRS} ${HYGON_HIP_INCLUDE_DIR}
                 ${_extra_capability_includes}
        LIBRARIES "${_library}"
        DEFINITIONS ${_definitions} ${HYGON_HIP_DEFINITIONS}
    )

    set(${include_output} "${_include}" PARENT_SCOPE)
    set(${library_output} "${_library}" PARENT_SCOPE)
    set(${definitions_output} "${_definitions}" PARENT_SCOPE)
endfunction()
