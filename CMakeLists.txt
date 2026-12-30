cmake_minimum_required(VERSION 3.25)
project(tinyLLM LANGUAGES CXX)

if(NOT MSVC)
  message(FATAL_ERROR "tinyLLM currently builds with MSVC only")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Everything except main.cpp, so the tests can link against it.
add_library(tinyllm_core STATIC
  src/bench.cpp
  src/bpe_tokenizer.cpp
  src/cpu_info.cpp
  src/decoder.cpp
  src/forward.cpp
  src/generate.cpp
  src/gguf.cpp
  src/kernels.cpp
  src/kernels_avx2.cpp
  src/mmap_file.cpp
  src/model.cpp
  src/perplexity.cpp
  src/quant.cpp
  src/quant_avx2.cpp
  src/sampler.cpp
  src/threadpool.cpp
  src/tokenizer.cpp
)
target_include_directories(tinyllm_core PUBLIC src)
target_compile_options(tinyllm_core PUBLIC /W4 /permissive- /utf-8 /arch:AVX2)

add_executable(tinyllm src/main.cpp)
target_link_libraries(tinyllm PRIVATE tinyllm_core)

add_executable(quantize src/quantize_main.cpp)
target_link_libraries(quantize PRIVATE tinyllm_core)

# Standalone measurements; see bench/RESULTS.md.
foreach(name memory_bandwidth token_times)
  add_executable(${name} bench/${name}.cpp)
  target_link_libraries(${name} PRIVATE tinyllm_core)
endforeach()

include(CTest)
if(BUILD_TESTING)
  add_subdirectory(tests)
endif()
