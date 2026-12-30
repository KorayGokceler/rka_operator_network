cmake_minimum_required(VERSION 3.20)
project(rka_operator_network VERSION 0.1.0 LANGUAGES C CXX)  # C: FindHDF5 try_compile (CMake < 3.24)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(RKA_BUILD_TESTS "Build unit tests" ON)
option(RKA_BUILD_BENCH "Build the benchmark programs (core/*/bench; those of MLFMA and the solver need RKA_BUILD_TESTS)" ON)
option(RKA_WERROR "Compiler warnings are errors" OFF)
set(RKA_SANITIZE "" CACHE STRING "Sanitizers, e.g. address;undefined (GCC and Clang; for testing, not for release)")
# Instruction set.  The default binary runs on every x86-64 CPU with AVX2 + FMA (x86-64-v3: Intel Haswell 2013 /
# AMD Zen 2017 and later), so it can be cached, copied to another machine or put in a container image.
#   -DRKA_NATIVE=ON          only for a binary that stays on the machine it is built on
#   -DRKA_ARCH=x86-64-v4     AVX-512 machines only: as fast as native there; v3 needs about 1.5x the time for dense MoM
#                            and 1.07x for MLFMA (Xeon 2.3 GHz, 1 thread).  x86-64-v2: older CPUs; empty: compiler default
# Other processors (ARM) get no flag.  A -march / -mcpu in CMAKE_CXX_FLAGS wins over all of this.
option(RKA_NATIVE "Compile for the CPU of this machine (-march=native); the binary may crash elsewhere" OFF)
set(RKA_ARCH "x86-64-v3" CACHE STRING "x86-64 instruction set level when RKA_NATIVE is OFF (-march value)")

include(CheckCXXCompilerFlag)
include(CheckCXXSourceCompiles)
check_cxx_source_compiles("
#if !defined(__x86_64__) && !defined(_M_X64)
#error not x86-64
#endif
int main() { return 0; }" RKA_X86_64)
set(RKA_ARCH_FLAGS "")
if(CMAKE_CXX_FLAGS MATCHES "(-march=|-mcpu=|/arch:)")
  set(RKA_ARCH_NOTE "from CMAKE_CXX_FLAGS")
elseif(RKA_NATIVE)
  check_cxx_compiler_flag(-march=native RKA_HAS_MARCH_NATIVE)
  check_cxx_compiler_flag(-mcpu=native RKA_HAS_MCPU_NATIVE)
  if(RKA_HAS_MARCH_NATIVE)
    set(RKA_ARCH_FLAGS -march=native)
  elseif(RKA_HAS_MCPU_NATIVE)                      # some ARM compilers
    set(RKA_ARCH_FLAGS -mcpu=native)
  endif()
elseif(RKA_X86_64 AND RKA_ARCH)
  string(MAKE_C_IDENTIFIER "RKA_HAS_MARCH_${RKA_ARCH}" RKA_ARCH_CHECK)
  check_cxx_compiler_flag(-march=${RKA_ARCH} ${RKA_ARCH_CHECK})
  if(${RKA_ARCH_CHECK})
    set(RKA_ARCH_FLAGS -march=${RKA_ARCH})
  elseif(RKA_ARCH STREQUAL "x86-64-v3" AND MSVC)
    set(RKA_ARCH_FLAGS /arch:AVX2)
  elseif(RKA_ARCH STREQUAL "x86-64-v3" AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")   # GCC < 11, Clang < 12
    set(RKA_ARCH_FLAGS -mavx2 -mfma -mbmi -mbmi2 -mf16c -mlzcnt -mmovbe -mpopcnt)
  else()
    message(WARNING "the compiler does not know -march=${RKA_ARCH}; building for its default CPU")
  endif()
endif()
if(RKA_ARCH_FLAGS)
  add_compile_options(${RKA_ARCH_FLAGS})
elseif(NOT RKA_ARCH_NOTE)
  set(RKA_ARCH_NOTE "compiler default")
endif()
message(STATUS "RKA instruction set: ${RKA_ARCH_FLAGS}${RKA_ARCH_NOTE} (${CMAKE_SYSTEM_PROCESSOR}, ${CMAKE_CXX_COMPILER_ID})")
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic -Wshadow -Wold-style-cast -Wnon-virtual-dtor -Woverloaded-virtual -Wformat=2)
  if(RKA_WERROR)
    add_compile_options(-Werror)
  endif()
  if(RKA_SANITIZE)
    string(REPLACE ";" "," RKA_SANITIZERS "${RKA_SANITIZE}")
    if(RKA_SANITIZERS MATCHES "undefined")
      string(APPEND RKA_SANITIZERS ",float-cast-overflow")
    endif()
    add_compile_options(-fsanitize=${RKA_SANITIZERS} -fno-sanitize-recover=all -fno-omit-frame-pointer -g1)
    add_link_options(-fsanitize=${RKA_SANITIZERS})
  endif()
endif()
# Eigen is under MPL-2.0; this stops the build if a part under another licence (LGPL) is ever included.
add_compile_definitions(EIGEN_MPL2_ONLY)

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
