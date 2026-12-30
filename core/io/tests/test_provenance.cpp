// Provenance written into the result file.
#include <gtest/gtest.h>
#include <hdf5.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "rka/io/sha256.hpp"

using rka::io::sha256_file;

namespace {
std::string digest(const std::string& content) {
  const auto p = (std::filesystem::temp_directory_path() / "rka_sha256.bin").string();
  std::ofstream(p, std::ios::binary) << content;
  return sha256_file(p);
}
}  // namespace

TEST(Provenance, Sha256MatchesPublishedValues) {  // FIPS 180-4 examples; lengths around the padding boundary
  EXPECT_EQ(digest(""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  EXPECT_EQ(digest("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  EXPECT_EQ(digest("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
  EXPECT_EQ(digest(std::string(1000000, 'a')), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
  EXPECT_EQ(sha256_file("/no/such/file"), "unknown");
}
