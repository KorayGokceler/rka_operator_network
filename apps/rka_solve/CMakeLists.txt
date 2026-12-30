# rka_solve: the solver command line tool (docs/contracts/solver_cli.md).
if(NOT TARGET rka_io)
  message(WARNING "apps/rka_solve: rka_io missing (HDF5 not found?), rka_solve is not built")
  return()
endif()

add_executable(rka_solve
  main.cpp
  solve_job.cpp
  spatial.cpp)
target_link_libraries(rka_solve PRIVATE rka::io rka::geometry rka::mom rka::solver rka::common)
target_compile_features(rka_solve PRIVATE cxx_std_20)
# 0.2.0: solver.block_size (block GMRES); cluster/truba checks it before the UAV profile runs
target_compile_definitions(rka_solve PRIVATE RKA_SOLVER_VERSION="0.2.0")
if(OpenMP_CXX_FOUND)
  target_link_libraries(rka_solve PRIVATE OpenMP::OpenMP_CXX)
endif()

# ---- provenance of the build, written into every result file (rka_build_info.h, renewed at each build)
string(TOUPPER "${CMAKE_BUILD_TYPE}" RKA_CONFIG)
get_directory_property(RKA_DIR_OPTIONS COMPILE_OPTIONS)
set(RKA_FLAGS_LIST ${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${RKA_CONFIG}} ${RKA_DIR_OPTIONS})
string(REPLACE ";" " " RKA_FLAGS_LIST "${RKA_FLAGS_LIST}")
separate_arguments(RKA_FLAGS_LIST UNIX_COMMAND "${RKA_FLAGS_LIST}")
list(FILTER RKA_FLAGS_LIST EXCLUDE REGEX "^-W|[/\"\\]")  # warnings do not change code; no paths in result files
string(REPLACE ";" " " RKA_FLAGS "${CMAKE_BUILD_TYPE}: ${RKA_FLAGS_LIST}")
foreach(lib IN ITEMS rka_mom rka_mlfma)  # flags of the numerical kernels
  if(TARGET ${lib})
    get_target_property(RKA_LIB_OPTIONS ${lib} COMPILE_OPTIONS)
    if(RKA_LIB_OPTIONS)
      list(REMOVE_ITEM RKA_LIB_OPTIONS ${RKA_DIR_OPTIONS})  # already listed
      list(FILTER RKA_LIB_OPTIONS EXCLUDE REGEX "^-W")
      string(REPLACE ";" " " RKA_LIB_OPTIONS "${RKA_LIB_OPTIONS}")
      string(APPEND RKA_FLAGS "; ${lib}: ${RKA_LIB_OPTIONS}")
    endif()
  endif()
endforeach()
set(RKA_GIT_COMMIT "" CACHE STRING "Commit of the sources, for builds without their git checkout (empty: ask git)")
set(RKA_GIT_DIRTY "" CACHE STRING "With RKA_GIT_COMMIT: 1 if the sources had local changes, 0 if not (empty: unknown)")
find_package(Git QUIET)
add_custom_target(rka_build_info
  COMMAND ${CMAKE_COMMAND} "-DSOURCE_DIR=${PROJECT_SOURCE_DIR}" "-DGIT=${GIT_EXECUTABLE}"
          "-DRKA_GIT_COMMIT=${RKA_GIT_COMMIT}" "-DRKA_GIT_DIRTY=${RKA_GIT_DIRTY}"
          "-DRKA_COMPILER=${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}" "-DRKA_FLAGS=${RKA_FLAGS}"
          "-DTEMPLATE=${CMAKE_CURRENT_SOURCE_DIR}/build_info.h.in" "-DOUT=${CMAKE_CURRENT_BINARY_DIR}/rka_build_info.h"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/git_info.cmake"
  BYPRODUCTS "${CMAKE_CURRENT_BINARY_DIR}/rka_build_info.h"
  VERBATIM)
add_dependencies(rka_solve rka_build_info)
target_include_directories(rka_solve PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")

if(WIN32)
  # UTF-8 as the process code page: paths with letters outside the system code page (user names) work.
  target_sources(rka_solve PRIVATE windows/rka_solve.rc)
  target_link_libraries(rka_solve PRIVATE psapi)
  if(MINGW)
    target_link_options(rka_solve PRIVATE -static)      # one file: no compiler DLLs next to it
  endif()
endif()

# MLFMA is optional: core/mlfma is developed independently (docs/contracts/mlfma_api.md).
# -DRKA_SOLVE_USE_MLFMA=OFF builds a dense-MoM-only rka_solve even if core/mlfma exists.
option(RKA_SOLVE_USE_MLFMA "Link rka_mlfma into rka_solve when the target exists" ON)
if(RKA_SOLVE_USE_MLFMA AND TARGET rka_mlfma)
  target_link_libraries(rka_solve PRIVATE rka_mlfma)
  target_compile_definitions(rka_solve PRIVATE RKA_HAVE_MLFMA=1)
endif()
