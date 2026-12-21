cmake_minimum_required(VERSION 3.18)

if(NOT DEFINED IAXL_PROJECT_VERSION)
    message(FATAL_ERROR "IAXL_PROJECT_VERSION must be provided by setup.py")
endif()

project(
    intel-accel-for-llm
    VERSION ${IAXL_PROJECT_VERSION}
    LANGUAGES C CXX)

set(DEVICE
    "cuda"
    CACHE STRING "Accelerator backend: cuda, xpu or cpu")
set_property(CACHE DEVICE PROPERTY STRINGS cuda xpu cpu)
if(NOT DEVICE MATCHES "^(cuda|xpu|cpu)$")
    message(FATAL_ERROR "Unsupported DEVICE=${DEVICE}; expected cuda, xpu or cpu")
endif()

option(BUILD_CPU_BIND_SUPPORT "Enable CPU binding support" OFF)
option(BUILD_AVX512_SUPPORT "Enable AVX512 support" OFF)
option(ENABLE_TORCH_PROFILER "Enable Torch profiler integration" ON)
if(DEVICE STREQUAL "cuda")
    option(ENABLE_NVTX "Enable NVTX profiling integration" ON)
else()
    option(ENABLE_NVTX "Enable NVTX profiling integration" OFF)
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
# torch headers (c10/core/AutogradState.h) use C++20 bit-field initializers
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT DEFINED CXX11_ABI)
    message(FATAL_ERROR "CXX11_ABI must be provided by setup.py")
endif()

find_package(
    Python
    COMPONENTS Interpreter Development
    REQUIRED)
find_package(pybind11 REQUIRED)

execute_process(
    COMMAND ${Python_EXECUTABLE} -c
            "import pathlib, torch; print(pathlib.Path(torch.__file__).resolve().parent)"
    OUTPUT_VARIABLE PYTORCH_PATH
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE PYTORCH_RESULT)
if(NOT PYTORCH_RESULT EQUAL 0)
    message(FATAL_ERROR "Failed to locate the active PyTorch installation")
endif()

set(IAXL_CSRC_DIR "${CMAKE_SOURCE_DIR}/iaxl/csrc")
set(IAXL_LIB_DIR
    "${CMAKE_SOURCE_DIR}/_lib"
    CACHE PATH "QAT library directory")

execute_process(
    COMMAND git rev-parse HEAD
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    OUTPUT_VARIABLE IAXL_COMMIT_ID
    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)

file(GLOB TORCH_EXT_SRCS CONFIGURE_DEPENDS "${IAXL_CSRC_DIR}/torch_ext/*.cpp")
file(GLOB KV_POOL_SRCS CONFIGURE_DEPENDS "${IAXL_CSRC_DIR}/kv_pool/*.cpp")
file(GLOB KV_ZIP_SRCS CONFIGURE_DEPENDS "${IAXL_CSRC_DIR}/kv_zip/*.cpp")
file(GLOB QAT_ZIP_SRCS CONFIGURE_DEPENDS "${IAXL_CSRC_DIR}/qat_zip/*.c")
file(GLOB CPU_ZIP_SRCS CONFIGURE_DEPENDS "${IAXL_CSRC_DIR}/cpu_zip/*.c")
file(GLOB IAA_ZIP_SRCS CONFIGURE_DEPENDS "${IAXL_CSRC_DIR}/iaa_zip/*.c")
file(GLOB COMMON_SRCS CONFIGURE_DEPENDS "${IAXL_CSRC_DIR}/common/*.c" "${IAXL_CSRC_DIR}/common/*.cpp")
file(GLOB KV_QUANT_SRCS CONFIGURE_DEPENDS "${IAXL_CSRC_DIR}/kv_quant/*.cpp")
set(IAXL_SRCS ${TORCH_EXT_SRCS} ${KV_POOL_SRCS} ${KV_ZIP_SRCS} ${QAT_ZIP_SRCS} ${CPU_ZIP_SRCS}
              ${IAA_ZIP_SRCS} ${COMMON_SRCS} ${KV_QUANT_SRCS})
# The codec families use AVX-512 (checked at run time in codec.cpp, which stays generic); tqmse
# also carries an AMX bf16 tile kernel, taken only when the CPU has AMX (tqmse.cpp).
set_source_files_properties(
    "${IAXL_CSRC_DIR}/kv_quant/intq.cpp"
    PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq")
set_source_files_properties(
    "${IAXL_CSRC_DIR}/kv_quant/tqmse.cpp"
    PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mamx-tile;-mamx-bf16")

if(DEVICE STREQUAL "cuda")
    list(APPEND IAXL_SRCS "${IAXL_CSRC_DIR}/kv_xfer/cuda.cpp" "${IAXL_CSRC_DIR}/kv_xfer/dsa.cpp")
    file(GLOB DSA_GD_SRCS CONFIGURE_DEPENDS "${IAXL_CSRC_DIR}/dsa_gd/*.c")
    list(APPEND IAXL_SRCS ${DSA_GD_SRCS})
    set_source_files_properties(${DSA_GD_SRCS} PROPERTIES COMPILE_OPTIONS
                                                          "-std=gnu11;-D_GNU_SOURCE")
elseif(DEVICE STREQUAL "xpu")
    list(APPEND IAXL_SRCS "${IAXL_CSRC_DIR}/kv_xfer/xpu.cpp")
else()
    list(APPEND IAXL_SRCS "${IAXL_CSRC_DIR}/kv_xfer/cpu.cpp")
endif()

# IAXL_QATLIB (optional): oot (default when unset/empty) = build the out-of-tree
# QAT20 package into _lib, intree = qatlib for the in-tree kernel driver: the system
# qatlib when pkg-config finds it, else qatlib IAXL_QATLIB_VERSION built into _lib.
if(NOT DEFINED IAXL_QATLIB)
    set(IAXL_QATLIB "$ENV{IAXL_QATLIB}")
endif()
if(NOT IAXL_QATLIB)
    set(IAXL_QATLIB "oot")
endif()

if(IAXL_QATLIB STREQUAL "intree")
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(QATLIB QUIET qatlib)
    if(QATLIB_FOUND)
        find_library(QAT_LIBRARY qat HINTS "${QATLIB_LIBDIR}" REQUIRED)
        find_library(USDM_LIBRARY usdm HINTS "${QATLIB_LIBDIR}" REQUIRED)
        set(QAT_INCLUDE_DIR "${QATLIB_INCLUDEDIR}/qat")
        set(QAT_LINK_LIBS ${QAT_LIBRARY} ${USDM_LIBRARY})
        add_custom_target(qat_userspace_libs)
        message(STATUS "QAT user space: system qatlib ${QATLIB_VERSION} (${QAT_LIBRARY})")
    else()
        set(QAT_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/_build/qatlib/install/include/qat")
        set(QAT_USERSPACE_LIBS "${IAXL_LIB_DIR}/libqat.so" "${IAXL_LIB_DIR}/libusdm.so"
                               "${QAT_INCLUDE_DIR}/cpa.h")
        add_custom_command(
            OUTPUT ${QAT_USERSPACE_LIBS}
            COMMAND ${CMAKE_COMMAND} -E make_directory "${IAXL_LIB_DIR}"
            COMMAND make -C "${IAXL_CSRC_DIR}" DEVICE=${DEVICE} IAXL_QATLIB=intree qat-userspace
            COMMENT "Building Intel qatlib user-space libraries"
            VERBATIM)
        add_custom_target(qat_userspace_libs DEPENDS ${QAT_USERSPACE_LIBS})
        set(QAT_LINK_LIBS qat usdm)
        message(STATUS "QAT user space: qatlib built from source (${IAXL_LIB_DIR})")
    endif()
elseif(IAXL_QATLIB STREQUAL "oot")
    set(QAT_USERSPACE_LIBS "${IAXL_LIB_DIR}/libqat_s.so" "${IAXL_LIB_DIR}/libusdm_drv_s.so")
    add_custom_command(
        OUTPUT ${QAT_USERSPACE_LIBS}
        COMMAND ${CMAKE_COMMAND} -E make_directory "${IAXL_LIB_DIR}"
        COMMAND make -C "${IAXL_CSRC_DIR}" DEVICE=${DEVICE} IAXL_QATLIB=oot qat-userspace
        COMMENT "Building Intel QAT user-space libraries"
        VERBATIM)
    add_custom_target(qat_userspace_libs DEPENDS ${QAT_USERSPACE_LIBS})
    set(QAT_INCLUDE_DIR "${IAXL_CSRC_DIR}/qat_zip/include")
    set(QAT_LINK_LIBS qat_s usdm_drv_s)
    message(STATUS "QAT user space: out-of-tree QAT20 package (${IAXL_LIB_DIR})")
else()
    message(FATAL_ERROR "IAXL_QATLIB=${IAXL_QATLIB}; expected oot or intree")
endif()

set(QPL_PREFIX "${CMAKE_SOURCE_DIR}/_build/qpl/install")
set(QPL_USERSPACE_LIBS "${IAXL_LIB_DIR}/libqpl.so" "${QPL_PREFIX}/include/qpl/qpl.h")
add_custom_command(
    OUTPUT ${QPL_USERSPACE_LIBS}
    COMMAND ${CMAKE_COMMAND} -E make_directory "${IAXL_LIB_DIR}"
    COMMAND make -C "${IAXL_CSRC_DIR}" DEVICE=${DEVICE} qpl-userspace
    COMMENT "Building Intel QPL (IAA) user-space library"
    VERBATIM)
add_custom_target(qpl_userspace_libs DEPENDS ${QPL_USERSPACE_LIBS})

pybind11_add_module(torch_ext ${IAXL_SRCS})
add_dependencies(torch_ext qat_userspace_libs qpl_userspace_libs)

target_compile_definitions(
    torch_ext
    PRIVATE TORCH_EXTENSION_NAME=torch_ext _GLIBCXX_USE_CXX11_ABI=${CXX11_ABI}
            IAXL_PROJECT_NAME="${PROJECT_NAME}" IAXL_PROJECT_VERSION="${PROJECT_VERSION}"
            IAXL_COMMIT_ID="${IAXL_COMMIT_ID}" IAXL_BUILD_TYPE="${CMAKE_BUILD_TYPE}"
            IAXL_DEVICE="${DEVICE}")
target_compile_options(
    torch_ext PRIVATE -O3 -fopenmp $<$<BOOL:${BUILD_AVX512_SUPPORT}>:-mavx2;-mavx512f;-mavx512bw>)
target_link_options(torch_ext PRIVATE -fopenmp)
target_include_directories(
    torch_ext
    PRIVATE "${PYTORCH_PATH}/include" "${PYTORCH_PATH}/include/torch/csrc/api/include"
            "${IAXL_CSRC_DIR}" "${IAXL_CSRC_DIR}/include" "${IAXL_CSRC_DIR}/torch_ext"
            "${QAT_INCLUDE_DIR}" "${QPL_PREFIX}/include")
target_link_directories(torch_ext PRIVATE "${PYTORCH_PATH}/lib" "${IAXL_LIB_DIR}")
find_package(ZLIB REQUIRED)
target_link_libraries(torch_ext PRIVATE torch torch_python ${QAT_LINK_LIBS} qpl ZLIB::ZLIB dl)

# RDMA (remote_pool) runs on NIXL, which DEVICE=cpu builds skip.
if(NOT DEVICE STREQUAL "cpu")
    target_sources(torch_ext PRIVATE "${IAXL_CSRC_DIR}/kv_xfer/rdma.cpp")
    find_path(NIXL_INCLUDE_DIR nixl.h HINTS $ENV{NIXL_INCLUDE_DIR} PATHS /usr/local/include NO_DEFAULT_PATH)
    find_library(NIXL_LIBRARY nixl HINTS $ENV{NIXL_LIB_DIR} PATHS /usr/local/lib/x86_64-linux-gnu NO_DEFAULT_PATH)
    if(NOT NIXL_INCLUDE_DIR OR NOT NIXL_LIBRARY)
        message(FATAL_ERROR "NIXL not found; set NIXL_INCLUDE_DIR / NIXL_LIB_DIR")
    endif()
    get_filename_component(NIXL_LIB_DIR "${NIXL_LIBRARY}" DIRECTORY)
    message(STATUS "NIXL: ${NIXL_INCLUDE_DIR} ${NIXL_LIBRARY}")
    target_include_directories(torch_ext PRIVATE "${NIXL_INCLUDE_DIR}")
    target_link_libraries(torch_ext PRIVATE "${NIXL_LIBRARY}")
endif()

if(DEVICE STREQUAL "cuda")
    find_package(CUDAToolkit REQUIRED)
    target_compile_definitions(torch_ext PRIVATE CUDA_SUPPORT=1 DSA_SUPPORT=1)
    target_include_directories(torch_ext PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    target_link_libraries(torch_ext PRIVATE ${CUDAToolkit_LIBRARIES} gdrapi dl)

    if(ENABLE_NVTX)
        file(GLOB _nvtx_pip_hints "/usr/local/lib/python*/dist-packages/nvidia/*/include"
             "/usr/lib/python*/dist-packages/nvidia/*/include")
        find_path(NVTX_INCLUDE_DIR "nvtx3/nvToolsExt.h"
                  HINTS ${CUDAToolkit_INCLUDE_DIRS} $ENV{NVTX_INCLUDE_DIR} ${_nvtx_pip_hints})
        if(NVTX_INCLUDE_DIR)
            target_compile_definitions(torch_ext PRIVATE ENABLE_NVTX=1)
            target_include_directories(torch_ext PRIVATE "${NVTX_INCLUDE_DIR}")
            message(STATUS "NVTX enabled from ${NVTX_INCLUDE_DIR}")
        else()
            message(WARNING "nvtx3/nvToolsExt.h not found; NVTX disabled")
        endif()
    endif()
elseif(DEVICE STREQUAL "xpu")
    target_compile_definitions(torch_ext PRIVATE XPU_SUPPORT=1)
else()
    target_compile_definitions(torch_ext PRIVATE CPU_SUPPORT=1)
endif()

if(ENABLE_TORCH_PROFILER)
    target_compile_definitions(torch_ext PRIVATE ENABLE_TORCH_PROFILER=1)
endif()

if(BUILD_CPU_BIND_SUPPORT)
    target_compile_definitions(torch_ext PRIVATE CPU_BIND_SUPPORT=1)
    target_link_libraries(torch_ext PRIVATE numa)
endif()

find_package(SQLite3 QUIET)
if(TARGET SQLite3::SQLite3)
    target_link_libraries(torch_ext PRIVATE SQLite3::SQLite3)
elseif(TARGET SQLite::SQLite3)
    target_link_libraries(torch_ext PRIVATE SQLite::SQLite3)
else()
    target_link_libraries(torch_ext PRIVATE sqlite3)
endif()

set_target_properties(
    torch_ext
    PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/iaxl"
               BUILD_RPATH "${IAXL_LIB_DIR}:${NIXL_LIB_DIR}"
               INSTALL_RPATH "${IAXL_LIB_DIR}:$ORIGIN:$ORIGIN/lib:$ORIGIN/../lib:${NIXL_LIB_DIR}")
