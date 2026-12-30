#pragma once
// SHA-256 (FIPS 180-4) of a file, to record which input a result was computed from.
#include <string>

namespace rka::io {

// 64 lower-case hex characters, the same as `sha256sum`; "unknown" if the file cannot be read.
std::string sha256_file(const std::string& path);

}  // namespace rka::io
