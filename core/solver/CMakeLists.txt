# core/solver: Krylov solvers + preconditioners (header-only library) and tests.
add_library(rka_solver INTERFACE)
add_library(rka::solver ALIAS rka_solver)
target_include_directories(rka_solver INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(rka_solver INTERFACE rka::common)
target_compile_features(rka_solver INTERFACE cxx_std_20)

if(RKA_BUILD_TESTS)
  add_executable(rka_solver_tests
    tests/test_krylov.cpp
    tests/test_preconditioners.cpp
    tests/test_direct_ops.cpp)
  target_link_libraries(rka_solver_tests PRIVATE rka::solver GTest::gtest_main)
  gtest_discover_tests(rka_solver_tests DISCOVERY_TIMEOUT 120)

  if(RKA_BUILD_BENCH)
    add_executable(rka_solver_bench bench/bench_solver.cpp)
    target_link_libraries(rka_solver_bench PRIVATE rka::solver)
  endif()
endif()
