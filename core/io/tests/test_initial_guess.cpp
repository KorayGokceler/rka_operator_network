// Vector files (solver.initial_guess, outputs.apply_operator) whose datasets do not belong together are refused.
#include <gtest/gtest.h>
#include <hdf5.h>

#include <complex>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

#include "rka/io/initial_guess.hpp"
#include "rka/io/job.hpp"

using namespace rka::io;

namespace {

constexpr std::size_t kN = 4;

void write(hid_t f, const char* name, hid_t type, const std::vector<hsize_t>& dims, const void* data) {
  const hid_t s = H5Screate_simple(static_cast<int>(dims.size()), dims.data(), nullptr);
  const hid_t d = H5Dcreate2(f, name, type, s, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  H5Dwrite(d, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, data);
  H5Dclose(d);
  H5Sclose(s);
}

std::string make(const std::string& name, hsize_t n_index, hsize_t re_rows, hsize_t im_rows, hsize_t im_cols,
                 double first_value = 1.0) {
  const std::string path = (std::filesystem::temp_directory_path() / ("rka_guess_" + name + ".h5")).string();
  const hid_t f = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
  std::vector<std::int32_t> index(n_index);
  for (std::size_t i = 0; i < index.size(); ++i) index[i] = static_cast<std::int32_t>(i);
  std::vector<double> re(re_rows * kN, 1.0), im(im_rows * im_cols, 2.0);
  re[0] = first_value;
  write(f, "excitation_index", H5T_NATIVE_INT32, {n_index}, index.data());
  write(f, "coeff_re", H5T_NATIVE_DOUBLE, {re_rows, kN}, re.data());
  write(f, "coeff_im", H5T_NATIVE_DOUBLE, {im_rows, im_cols}, im.data());
  H5Fclose(f);
  return path;
}

}  // namespace

TEST(InitialGuess, ReadsMatchingDatasets) {
  const InitialGuessFile file(make("ok", 2, 2, 2, kN), kN);
  std::vector<std::complex<double>> x(kN);
  ASSERT_TRUE(file.has(1));
  file.read(1, x.data());
  EXPECT_EQ(x[3], std::complex<double>(1.0, 2.0));
}

TEST(InitialGuess, RejectsLongerIndex) {
  EXPECT_THROW(InitialGuessFile(make("long", 5000, 2, 2, kN), kN), ConfigError);
}

TEST(InitialGuess, RejectsShorterIndex) {
  EXPECT_THROW(InitialGuessFile(make("short", 1, 2, 2, kN), kN), ConfigError);
}

TEST(InitialGuess, RejectsDifferentImaginaryShape) {
  EXPECT_THROW(InitialGuessFile(make("rows", 2, 2, 1, kN), kN), ConfigError);
  EXPECT_THROW(InitialGuessFile(make("cols", 2, 2, 2, kN - 1), kN), ConfigError);
}

TEST(InitialGuess, RejectsNaN) {
  const InitialGuessFile file(make("nan", 2, 2, 2, kN, std::numeric_limits<double>::quiet_NaN()), kN);
  std::vector<std::complex<double>> x(kN);
  EXPECT_THROW(file.read(0, x.data()), ConfigError);
  EXPECT_NO_THROW(file.read(1, x.data()));
}
