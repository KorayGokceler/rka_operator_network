cmake_minimum_required(VERSION 3.20)
project(rka_operator_network VERSION 0.1.0 LANGUAGES C CXX)  # C: FindHDF5 try_compile (CMake < 3.24)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(RKA_BUILD_TESTS "Build unit tests" ON)
option(RKA_NATIVE "Compile with -march=native" ON)

if(RKA_NATIVE AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-march=native)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wno-unused-parameter)
endif()

find_package(Eigen3 3.4 REQUIRED NO_MODULE)
find_package(OpenMP)
find_package(HDF5 COMPONENTS C)
find_package(nlohmann_json 3 QUIET)

if(RKA_BUILD_TESTS)
  find_package(GTest REQUIRED)
  enable_testing()
  include(GoogleTest)
endif()

# Each module owns its own CMakeLists.txt; modules are added only if present,
# so parallel development of modules does not require editing this file.
set(RKA_MODULES
  core/common
  core/geometry
  core/quadrature
  core/mom
  core/solver
  core/mlfma
  core/io
  apps/rka_solve
)
foreach(mod IN LISTS RKA_MODULES)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${mod}/CMakeLists.txt)
    add_subdirectory(${mod})
  endif()
endforeach()
