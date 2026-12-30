add_library(rka_geometry STATIC
  src/mesh.cpp
  src/topology.cpp
  src/rwg.cpp
  src/generators.cpp
  src/io.cpp
  src/prepare.cpp)
add_library(rka::geometry ALIAS rka_geometry)
target_include_directories(rka_geometry PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(rka_geometry PUBLIC rka::common)
target_compile_features(rka_geometry PUBLIC cxx_std_20)
set_target_properties(rka_geometry PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(RKA_BUILD_TESTS)
  add_executable(rka_geometry_tests tests/test_geometry.cpp tests/test_mesh_reader_checks.cpp)
  target_link_libraries(rka_geometry_tests PRIVATE rka::geometry GTest::gtest_main)
  target_compile_definitions(rka_geometry_tests PRIVATE RKA_GEOMETRY_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
  gtest_discover_tests(rka_geometry_tests DISCOVERY_TIMEOUT 60)
endif()
