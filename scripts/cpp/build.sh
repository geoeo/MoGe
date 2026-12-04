#!/usr/bin/env bash
# Build scripts/cpp/depth_aoti.cpp against the libtorch that ships inside the Python
# torch wheel, so that the loader is the very torch that compiled the packages.
#
#   bash scripts/cpp/build.sh [output binary]      (default: outputs/cpp/depth_aoti)
#
# Plain g++; the devcontainer has no cmake. The binary finds libtorch through an rpath
# into the conda environment, so it runs without LD_LIBRARY_PATH.
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
python="${PYTHON:-/opt/conda/envs/moge3/bin/python}"
output="${1:-$repo_root/outputs/cpp/depth_aoti}"

torch_dir="$("$python" -c 'import os, torch; print(os.path.dirname(torch.__file__))')"
# The wheel is built with the pre-C++11 std::string ABI or not; ask it.
cxx11_abi="$("$python" -c 'import torch; print(int(torch.compiled_with_cxx11_abi()))')"

mkdir -p "$(dirname "$output")"
"${CXX:-g++}" -std=c++20 -O2 -Wall \
    -D_GLIBCXX_USE_CXX11_ABI="$cxx11_abi" \
    -I "$torch_dir/include" \
    -I "$torch_dir/include/torch/csrc/api/include" \
    "$repo_root/scripts/cpp/depth_aoti.cpp" \
    -o "$output" \
    -L "$torch_dir/lib" -Wl,-rpath,"$torch_dir/lib" \
    -Wl,--no-as-needed -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -Wl,--as-needed

echo "built $output"
