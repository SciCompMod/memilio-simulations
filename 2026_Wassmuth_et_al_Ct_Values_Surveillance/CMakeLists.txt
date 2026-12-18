cmake_minimum_required(VERSION 3.13)

project(memilio-simulations-2026_Wassmuth_et_al_Ct_Values VERSION 1.0.0)

# Download MEmilio with the git tag defined in git_tag.cmake.
include(${CMAKE_SOURCE_DIR}/git_tag.cmake)
# If git tag is not set, throw error.
if(NOT DEFINED GIT_TAG_MEMILIO)
  message(FATAL_ERROR "GIT_TAG_MEMILIO is not defined. Please make sure the git_tag.cmake file is correct.")
endif()

# FetchContent to fetch the MEmilio library in the correct version.
include(FetchContent)

# Command used to patch differences from the development branch to GIT_TAG_MEMILIO.
set(memilio_patch git apply ${CMAKE_CURRENT_SOURCE_DIR}/memilio_ct_surveillance.patch)

FetchContent_Declare(
  memilio
  GIT_REPOSITORY https://github.com/SciCompMod/memilio.git
  GIT_TAG ${GIT_TAG_MEMILIO}
  # Apply the patch, but only once.
  PATCH_COMMAND ${memilio_patch}
  UPDATE_DISCONNECTED 1
)

# Only the sources are needed here: the Python package builds the C++ library itself (install.sh).
FetchContent_MakeAvailable(memilio)

# Virtual environment in build/venv with the patched memilio-simulation and the packages of requirements.txt.
add_custom_target(install_memilio_py ALL
  COMMAND bash ../install.sh
)
