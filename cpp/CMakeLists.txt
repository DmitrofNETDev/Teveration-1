# Teveration 1 C++ runtime. Builds on PrismML's llama.cpp fork (it has the ternary tensor type and Qwen3.5):
#
#   git clone -b prism https://github.com/PrismML-Eng/llama.cpp
#   cmake -S cpp -B build -DLLAMA_DIR=<that checkout> -DCMAKE_BUILD_TYPE=Release [-DGGML_CUDA=ON | -DGGML_VULKAN=ON | -DGGML_HIP=ON]
#   cmake --build build --config Release -j
cmake_minimum_required(VERSION 3.20)
project(teveration LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(LLAMA_DIR "" CACHE PATH "checkout of PrismML-Eng/llama.cpp (branch prism)")
if(NOT EXISTS "${LLAMA_DIR}/include/llama.h")
    message(FATAL_ERROR "set -DLLAMA_DIR=<checkout of PrismML-Eng/llama.cpp>")
endif()

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)          # one self-contained executable
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
add_subdirectory(${LLAMA_DIR} llama.cpp EXCLUDE_FROM_ALL)
add_subdirectory(${LLAMA_DIR}/tools/mtmd mtmd EXCLUDE_FROM_ALL)      # the vision tower (clip.cpp)

add_library(teveration_core STATIC image_net.cpp backbone.cpp runtime.cpp clip_bpe.cpp)
target_include_directories(teveration_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${LLAMA_DIR}/tools/mtmd ${LLAMA_DIR}/vendor)
target_include_directories(teveration_core PRIVATE ${LLAMA_DIR}/src)
target_link_libraries(teveration_core PUBLIC llama ggml mtmd)

add_executable(teveration main.cpp server.cpp)
target_link_libraries(teveration PRIVATE teveration_core cpp-httplib)
if(WIN32)
    target_link_libraries(teveration PRIVATE ws2_32)
endif()

# the C interface every binding uses: libteveration.dll / .so / .dylib
add_library(teveration_shared SHARED capi.cpp)
set_target_properties(teveration_shared PROPERTIES OUTPUT_NAME teveration PREFIX lib C_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden)
target_link_libraries(teveration_shared PRIVATE teveration_core)

install(TARGETS teveration teveration_shared RUNTIME DESTINATION bin LIBRARY DESTINATION bin)
