cmake_minimum_required(VERSION 3.13)

project(memilio-simulations-2026_Schmieding_Zunker_et_al_Simultaneous VERSION 1.0.0)

option(FLOW_PAPER_NATIVE "Optimize for the build host (-march=native), as in the paper." ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(FLOW_PAPER_NATIVE)
  string(APPEND CMAKE_CXX_FLAGS_RELEASE " -march=native")
endif()

# Executables should be stored in the build/bin/ folder.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# Download MEmilio with the git tag defined in git_tag.cmake.
include(${CMAKE_SOURCE_DIR}/git_tag.cmake)

if(NOT DEFINED GIT_TAG_MEMILIO)
  message(FATAL_ERROR "GIT_TAG_MEMILIO is not defined. Please make sure the git_tag.cmake file is correct.")
endif()

include(FetchContent)

FetchContent_Declare(
  memilio
  GIT_REPOSITORY https://github.com/SciCompMod/memilio.git
  GIT_TAG ${GIT_TAG_MEMILIO}
  SOURCE_SUBDIR cpp
)

# Disable some options for the build.
set(MEMILIO_BUILD_TESTS OFF CACHE BOOL "")
set(MEMILIO_BUILD_EXAMPLES OFF CACHE BOOL "")
set(MEMILIO_BUILD_SIMULATIONS OFF CACHE BOOL "")
set(MEMILIO_ENABLE_HDF5 OFF CACHE BOOL "")
set(MEMILIO_ENABLE_WARNINGS_AS_ERRORS OFF CACHE BOOL "")

FetchContent_MakeAvailable(memilio)
# Build only the MEmilio libraries used below, not all MEmilio models.
set_property(DIRECTORY "${memilio_SOURCE_DIR}/cpp" PROPERTY EXCLUDE_FROM_ALL ON)

# Google Benchmark in the version used by MEmilio.
set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(BENCHMARK_DOWNLOAD_DEPENDENCIES OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
FetchContent_Declare(benchmark
  GIT_REPOSITORY https://github.com/google/benchmark.git
  GIT_TAG v1.6.1)
FetchContent_MakeAvailable(benchmark)

add_executable(flow_paper_numerics flow_paper_numerics.cpp)
target_link_libraries(flow_paper_numerics PRIVATE memilio ode_sir ode_seir ode_secir ode_secirts)

add_executable(flow_paper_runtime flow_paper_runtime.cpp)
target_link_libraries(flow_paper_runtime PRIVATE memilio ode_seir ode_secir ode_secirts benchmark::benchmark)
