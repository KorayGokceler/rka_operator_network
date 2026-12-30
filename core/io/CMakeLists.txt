# core/io: job.json parsing, JSON-lines event emitter, HDF5 result writer (docs/contracts/*).
if(NOT HDF5_FOUND)
  message(WARNING "core/io: HDF5 not found, rka_io (and rka_solve) are not built")
  return()
endif()

add_library(rka_io STATIC
  src/job.cpp
  src/events.cpp
  src/result_writer.cpp
  src/sha256.cpp
  src/initial_guess.cpp)
add_library(rka::io ALIAS rka_io)
target_include_directories(rka_io PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(rka_io PUBLIC rka::common)
target_compile_features(rka_io PUBLIC cxx_std_20)
set_target_properties(rka_io PROPERTIES POSITION_INDEPENDENT_CODE ON)

# nlohmann/json: imported target if root found it, else the plain include path.
if(TARGET nlohmann_json::nlohmann_json)
  target_link_libraries(rka_io PUBLIC nlohmann_json::nlohmann_json)
else()
  find_path(RKA_NLOHMANN_INCLUDE_DIR nlohmann/json.hpp REQUIRED)
  target_include_directories(rka_io PUBLIC ${RKA_NLOHMANN_INCLUDE_DIR})
endif()

# HDF5 C API
if(TARGET HDF5::HDF5)
  target_link_libraries(rka_io PUBLIC HDF5::HDF5)
else()
  target_include_directories(rka_io PUBLIC ${HDF5_INCLUDE_DIRS})
  target_link_libraries(rka_io PUBLIC ${HDF5_C_LIBRARIES})
endif()

if(RKA_BUILD_TESTS)
  add_executable(rka_io_tests tests/test_io.cpp tests/test_job_limits.cpp tests/test_initial_guess.cpp tests/test_provenance.cpp)
  target_link_libraries(rka_io_tests PRIVATE rka::io GTest::gtest_main)
  gtest_discover_tests(rka_io_tests DISCOVERY_TIMEOUT 60)
endif()
