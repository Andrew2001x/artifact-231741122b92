#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/../../../plain-inference/DDPM"
vendor="$PWD/upstream/FSSDM/code/cipher-inference/DDPM2"
prefix="$HOME/miniconda3/envs/shark"
out="${FDM_BUILD_DIR:-$PWD/build/cipher-cifar10-fixed}"
base="$PWD/build/cifar10-shark-host"
mkdir -p "$out"
"$prefix/bin/cmake" -S "$vendor" -B "$base" -DCMAKE_BUILD_TYPE=Release \
    -DEigen3_DIR="$prefix/share/eigen3/cmake" -DCMAKE_CXX_COMPILER=/usr/bin/g++ -DCMAKE_C_COMPILER=/usr/bin/gcc \
    -DCMAKE_CXX_FLAGS=-DFDM_CORRECT_BEAVER
"$prefix/bin/cmake" --build "$base" --target shark --parallel 8
python tools/cipher/prepare_backend.py "$out"
/usr/bin/g++ -std=gnu++2a -O3 -DNDEBUG -march=native -maes -fopenmp -Wno-ignored-attributes -Wno-deprecated-declarations \
  -DFDM_MATCHED -I"$out" -Itools/cipher -I"$vendor/benchmarks" -I"$vendor/include" \
  -I"$vendor/ext/cryptoTools" -I"$prefix/include/eigen3" tools/cipher/bench.cpp \
  "$base/libshark.a" "$base/ext/cryptoTools/libcryptoTools.a" -o "$out/benchmark-fdm.next"
mv "$out/benchmark-fdm.next" "$out/benchmark-fdm"
sha256sum "$out/benchmark-fdm"
