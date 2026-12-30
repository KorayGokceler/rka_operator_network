add_library(rka_mom STATIC
  src/assembler.cpp
  src/excitation.cpp
  src/farfield.cpp
  src/basis_quadrature.cpp
  src/solver.cpp)
add_library(rka::mom ALIAS rka_mom)
target_include_directories(rka_mom PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(rka_mom PUBLIC rka::geometry rka::quadrature rka::common)
target_compile_features(rka_mom PUBLIC cxx_std_20)
set_target_properties(rka_mom PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  # std::complex multiplication without the NaN/Inf recovery path (large speed-up of the fill loops)
  target_compile_options(rka_mom PRIVATE -fcx-limited-range)
endif()

if(RKA_BUILD_BENCH)
  add_executable(rka_mom_bench tests/bench_mom.cpp)
  target_link_libraries(rka_mom_bench PRIVATE rka::mom)
endif()

if(RKA_BUILD_TESTS)
  add_executable(rka_mom_tests tests/test_mom.cpp)
  target_link_libraries(rka_mom_tests PRIVATE rka::mom GTest::gtest_main)
  gtest_discover_tests(rka_mom_tests DISCOVERY_TIMEOUT 300 PROPERTIES TIMEOUT 600)
endif()
