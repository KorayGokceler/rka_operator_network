# core/mlfma: Multilevel Fast Multipole Algorithm for the RWG MoM matrix (EFIE / MFIE / CFIE).
add_library(rka_mlfma STATIC
  src/sampling.cpp
  src/translation.cpp
  src/octree.cpp
  src/leaf.cpp
  src/near_field.cpp
  src/mlfma.cpp)
add_library(rka::mlfma ALIAS rka_mlfma)
target_include_directories(rka_mlfma PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(rka_mlfma PUBLIC rka::mom rka::geometry rka::solver)
target_compile_features(rka_mlfma PUBLIC cxx_std_20)
set_target_properties(rka_mlfma PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(rka_mlfma PRIVATE -O3 -ffp-contract=fast -fno-math-errno)
endif()

if(RKA_BUILD_TESTS)
  add_executable(rka_mlfma_tests tests/test_mlfma.cpp)
  target_link_libraries(rka_mlfma_tests PRIVATE rka::mlfma GTest::gtest_main)
  gtest_discover_tests(rka_mlfma_tests DISCOVERY_TIMEOUT 120 PROPERTIES TIMEOUT 300)

  if(RKA_BUILD_BENCH)
    # benchmarks (not tests): scaling table / memory breakdown and RCS + preconditioner study; the Mie series is taken from
    # core/mom/tests/mie.hpp
    add_executable(rka_mlfma_bench_scaling bench/bench_scaling.cpp)
    target_link_libraries(rka_mlfma_bench_scaling PRIVATE rka::mlfma)
    target_include_directories(rka_mlfma_bench_scaling PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../mom/tests)
    add_executable(rka_mlfma_bench_rcs bench/bench_rcs.cpp)
    target_link_libraries(rka_mlfma_bench_rcs PRIVATE rka::mlfma)
    target_include_directories(rka_mlfma_bench_rcs PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../mom/tests)
    add_executable(rka_mlfma_bench_mesh bench/bench_mesh.cpp)
    target_link_libraries(rka_mlfma_bench_mesh PRIVATE rka::mlfma)
    add_executable(rka_mlfma_bench_open bench/bench_open.cpp)
    target_link_libraries(rka_mlfma_bench_open PRIVATE rka::mlfma)
  endif()
endif()
