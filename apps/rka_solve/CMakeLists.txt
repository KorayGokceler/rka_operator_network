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
