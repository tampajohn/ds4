#!/bin/sh
set -eu
export MACOSX_DEPLOYMENT_TARGET=$(sw_vers -productVersion | cut -d. -f1,2)
a=experiments/ane
r=$a/rust
d=../ane-ds4
m=$("${MLX_PYTHON:-python3}" -c 'import mlx.core as mx, pathlib; print(pathlib.Path(mx.__file__).parent)')
make -f "$a/Makefile" "$d/gdn-worker" "$d/sme.dylib"
xcrun clang -dynamiclib -install_name @rpath/libtriadsme.dylib -O3 -mcpu=apple-m4 -fblocks "$a/sme.c" -o "$d/libtriadsme.dylib"
xcrun clang++ -std=c++20 -O3 -I"$m/include" -c "$r/gpu.cpp" -o "$d/gpu.o"
xcrun swiftc -O -whole-module-optimization -emit-library "$r/bridge.swift" -o "$d/libgate.dylib" -Xlinker -install_name -Xlinker @rpath/libgate.dylib
rustc --edition 2024 -C opt-level=3 -C lto=fat -C codegen-units=1 -C target-cpu=native "$r/main.rs" \
  -l triadsme -C link-arg="$d/gpu.o" -L "$m/lib" -L "$d" -l mlx -l c++ -l gate \
  -C link-arg=-Wl,-rpath,"$m/lib" -C link-arg=-Wl,-rpath,@executable_path -o "$d/triad-rs"
