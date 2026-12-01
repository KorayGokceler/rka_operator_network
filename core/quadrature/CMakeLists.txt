add_library(rka_quadrature STATIC
  src/triangle_rules.cpp
  src/singular.cpp)
add_library(rka::quadrature ALIAS rka_quadrature)
target_include_directories(rka_quadrature PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(rka_quadrature PUBLIC rka::common)
target_compile_features(rka_quadrature PUBLIC cxx_std_20)
set_target_properties(rka_quadrature PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(RKA_BUILD_TESTS)
  add_executable(rka_quadrature_tests tests/test_quadrature.cpp)
  target_link_libraries(rka_quadrature_tests PRIVATE rka::quadrature GTest::gtest_main)
  gtest_discover_tests(rka_quadrature_tests DISCOVERY_TIMEOUT 60)
endif()
