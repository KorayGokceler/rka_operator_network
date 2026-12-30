#!/usr/bin/env bash
# Build the solver of the installed application as one static file (no DLLs or shared libraries next to it).
#   desktop/packaging/solver.sh windows|linux <work folder> <output folder>
# windows: cross-compiled on Linux.   linux: runs on every x86-64 Linux with AVX2, whatever its libraries are.
#   sudo apt-get install cmake ninja-build libeigen3-dev nlohmann-json3-dev g++ g++-mingw-w64-x86-64
# HDF5 is built from its release source, checked against a fixed SHA-256; <work folder>/<system>/h5 is kept.
set -euo pipefail
sys=$1
repo=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$2/$sys" "$3"
top=$(cd "$2" && pwd) work=$(cd "$2/$sys" && pwd) out=$(cd "$3" && pwd)
hdf5=1.14.6
sha=e4defbac30f50d64e1556374aa49e574417c9e72c6b1de7a4ff88c4b1bea6e9b
tool=() cc=gcc exe=rka_solve strip=strip
if [ "$sys" = windows ]; then
  cc=x86_64-w64-mingw32-gcc-posix exe=rka_solve.exe strip=x86_64-w64-mingw32-strip
  cat > "$work/toolchain.cmake" <<EOF
set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_SYSTEM_PROCESSOR AMD64)
set(CMAKE_C_COMPILER x86_64-w64-mingw32-gcc-posix)
set(CMAKE_CXX_COMPILER x86_64-w64-mingw32-g++-posix)
set(CMAKE_RC_COMPILER x86_64-w64-mingw32-windres)
set(CMAKE_FIND_ROOT_PATH /usr/x86_64-w64-mingw32 $work/h5)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
EOF
  tool=(-DCMAKE_TOOLCHAIN_FILE="$work/toolchain.cmake")
elif [ "$sys" != linux ]; then
  echo "windows or linux" >&2; exit 2
fi
if [ ! -f "$work/h5/lib/libhdf5.a" ]; then
  [ -f "$top/hdf5.tar.gz" ] || curl -fsSL --retry 3 -o "$top/hdf5.tar.gz" \
    "https://github.com/HDFGroup/hdf5/releases/download/hdf5_$hdf5/hdf5-$hdf5.tar.gz"
  echo "$sha  $top/hdf5.tar.gz" | sha256sum -c -
  rm -rf "$work/h5src" && mkdir "$work/h5src" && tar -xzf "$top/hdf5.tar.gz" -C "$work/h5src" --strip-components=2
  cmake -S "$work/h5src" -B "$work/h5build" -G Ninja "${tool[@]}" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$work/h5" -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF \
    -DHDF5_BUILD_TOOLS=OFF -DHDF5_BUILD_EXAMPLES=OFF -DHDF5_BUILD_CPP_LIB=OFF -DHDF5_BUILD_HL_LIB=OFF \
    -DHDF5_ENABLE_Z_LIB_SUPPORT=OFF -DHDF5_ENABLE_SZIP_SUPPORT=OFF
  cmake --build "$work/h5build" && cmake --install "$work/h5build"
fi
# header-only libraries of the build machine, apart from its other headers
rm -rf "$work/inc" && mkdir "$work/inc"
ln -s /usr/include/nlohmann "$work/inc/nlohmann"
cmake -S "$repo" -B "$work/solver" -G Ninja "${tool[@]}" \
  -DCMAKE_BUILD_TYPE=Release -DRKA_BUILD_TESTS=OFF -DEigen3_DIR=/usr/share/eigen3/cmake \
  -DCMAKE_DISABLE_FIND_PACKAGE_nlohmann_json=ON -DRKA_NLOHMANN_INCLUDE_DIR="$work/inc" \
  -DHDF5_ROOT="$work/h5" -DHDF5_USE_STATIC_LIBRARIES=ON -DHDF5_NO_FIND_PACKAGE_CONFIG_FILE=ON \
  -DHDF5_C_INCLUDE_DIR="$work/h5/include" -DHDF5_C_LIBRARY_hdf5="$work/h5/lib/libhdf5.a" -DHDF5_INCLUDE_DIRS="$work/h5/include" \
  -DCMAKE_EXE_LINKER_FLAGS=-static -DOpenMP_gomp_LIBRARY="$($cc -print-file-name=libgomp.a)"
cmake --build "$work/solver" --target rka_solve
grep -q RKA_HAVE_MLFMA "$work/solver/compile_commands.json"
$strip -o "$out/$exe" "$work/solver/apps/rka_solve/$exe"
if [ "$sys" = windows ]; then
  if x86_64-w64-mingw32-objdump -p "$out/$exe" | grep -E 'DLL Name: (lib|hdf5)'; then
    echo "rka_solve.exe needs a DLL that Windows does not have" >&2; exit 1
  fi
else
  if readelf -d "$out/$exe" | grep NEEDED; then echo "rka_solve is not static" >&2; exit 1; fi
  "$out/$exe" --version
fi
ls -l "$out/$exe"
