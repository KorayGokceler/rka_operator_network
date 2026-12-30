// Jobs whose size limits must be checked before anything of that size is built.
#include <gtest/gtest.h>

#include <string>

#include "rka/io/job.hpp"

using namespace rka::io;

namespace {
std::string message_of(const std::string& job) {
  try {
    parse_job_config(job);
  } catch (const ConfigError& e) {
    return e.what();
  }
  return "accepted";
}
}  // namespace

TEST(Job, RejectsHugeAngleGrid) {
  // 100001 x 100001 angles: 160 GB if the grid were built first
  const std::string axis = R"({"start":0,"stop":100000,"step":1})";
  EXPECT_EQ(message_of(R"({"mesh":{"file":"a.msh"},"excitation":{"theta_deg":)" + axis + R"(,"phi_deg":)" + axis + "}}"),
            "uyarım sayısı çok büyük");
  EXPECT_EQ(message_of(R"({"mesh":{"file":"a.msh"},"excitation":{"mode":"bistatic","theta_deg":0},"observation":{"theta_deg":)" +
                       axis + R"(,"phi_deg":)" + axis + "}}"),
            "bistatik gözlem x uyarım sayısı çok büyük");
}
