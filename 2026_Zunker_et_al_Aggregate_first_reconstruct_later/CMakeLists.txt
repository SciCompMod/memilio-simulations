cmake_minimum_required(VERSION 3.18)

project(memilio-simulations-2026_Zunker_et_al_Aggregate VERSION 1.0.0 LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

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
set(MEMILIO_BUILD_TESTS OFF CACHE BOOL "")
set(MEMILIO_BUILD_EXAMPLES OFF CACHE BOOL "")
set(MEMILIO_BUILD_SIMULATIONS OFF CACHE BOOL "")
set(MEMILIO_ENABLE_HDF5 OFF CACHE BOOL "")
set(MEMILIO_ENABLE_WARNINGS_AS_ERRORS OFF CACHE BOOL "")
FetchContent_MakeAvailable(memilio)

# Google Benchmark for the deterministic runtime comparisons.
set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(BENCHMARK_DOWNLOAD_DEPENDENCIES OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_WERROR OFF CACHE BOOL "" FORCE)
FetchContent_Declare(benchmark
  GIT_REPOSITORY https://github.com/google/benchmark.git
  GIT_TAG v1.6.1)
FetchContent_MakeAvailable(benchmark)

# Aggregate model (lsmm) and operator implementations used in the paper. They are not part of MEmilio.
include_directories(${CMAKE_SOURCE_DIR}/include)

foreach(target sir_stochastic sir_tau_study check_sir_age seir_germany_stochastic)
  add_executable(${target} simulations/${target}.cpp)
  target_link_libraries(${target} PRIVATE memilio)
endforeach()

add_executable(sir_deterministic simulations/sir_deterministic.cpp)
target_link_libraries(sir_deterministic PRIVATE memilio ode_sir)

add_executable(seir_germany simulations/seir_germany.cpp)
target_link_libraries(seir_germany PRIVATE memilio ode_seir)

add_executable(ode_seir_benchmark_w_sim simulations/ode_seir_benchmark_w_sim.cpp)
target_link_libraries(ode_seir_benchmark_w_sim PRIVATE memilio ode_seir benchmark::benchmark)

add_executable(ode_secirts_benchmark_stage_aligned simulations/ode_secirts_benchmark_stage_aligned.cpp)
target_link_libraries(ode_secirts_benchmark_stage_aligned PRIVATE memilio ode_secirts benchmark::benchmark)
