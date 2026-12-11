cmake_minimum_required(VERSION 3.12)
project(anpr_v2n LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(TVM_ROOT $ENV{TVM_HOME})
set(PRODUCT $ENV{PRODUCT})
set(EXE_NAME anpr_v2n)

if(NOT PRODUCT STREQUAL "V2N")
    message(FATAL_ERROR "This application targets the Renesas RZ/V2N. Set PRODUCT=V2N.")
endif()
if(NOT TVM_ROOT)
    message(FATAL_ERROR "TVM_HOME is not set. Build inside the RZ/V2N AI SDK container.")
endif()

find_package(OpenCV REQUIRED)

include_directories(${OpenCV_INCLUDE_DIRS})
include_directories(${TVM_ROOT}/include)
include_directories(${TVM_ROOT}/3rdparty/dlpack/include)
include_directories(${TVM_ROOT}/3rdparty/dmlc-core/include)
include_directories(${TVM_ROOT}/3rdparty/compiler-rt)
include_directories(${CMAKE_SOURCE_DIR}/drp-ai_tvm_v251)

set(TVM_RUNTIME_LIB ${TVM_ROOT}/build_runtime/libtvm_runtime.so)
set(SOURCE
    ${CMAKE_SOURCE_DIR}/alert_writer.cpp
    ${CMAKE_SOURCE_DIR}/cct.cpp
    ${CMAKE_SOURCE_DIR}/main.cpp
    ${CMAKE_SOURCE_DIR}/plate_list.cpp
    ${CMAKE_SOURCE_DIR}/runtime_utils.cpp
    ${CMAKE_SOURCE_DIR}/stabilizer.cpp
    ${CMAKE_SOURCE_DIR}/tracker.cpp
    ${CMAKE_SOURCE_DIR}/video_source.cpp
    ${CMAKE_SOURCE_DIR}/yolo.cpp
    ${CMAKE_SOURCE_DIR}/drp-ai_tvm_v251/MeraDrpRuntimeWrapper.cpp
)

add_executable(${EXE_NAME} ${SOURCE})
target_compile_definitions(${EXE_NAME} PRIVATE V2H V2N)
target_compile_options(${EXE_NAME} PRIVATE -O3 -mtune=cortex-a55 -Wall -Wextra -Wpedantic)
target_link_libraries(${EXE_NAME} PRIVATE pthread ${OpenCV_LIBS} ${TVM_RUNTIME_LIB})
