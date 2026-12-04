# Build scripts/cpp/depth_aoti.cpp with cmake, against the libtorch inside the Python
# torch wheel (so the loader is the torch that compiled the packages):
#
#   cmake -S scripts/cpp -B outputs/cpp/build \
#       -DCMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
#   cmake --build outputs/cpp/build
#   outputs/cpp/build/depth_aoti <moge_depth.pt2> <snapshot.pt2> --precision fp16
#
# scripts/cpp/build.sh does the same with one g++ call, for a machine without cmake.
cmake_minimum_required(VERSION 3.18)
project(moge_depth_aoti LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Torch REQUIRED)

add_executable(depth_aoti depth_aoti.cpp)
target_link_libraries(depth_aoti PRIVATE "${TORCH_LIBRARIES}")
# torch 2.15's headers need C++20.
target_compile_features(depth_aoti PRIVATE cxx_std_20)
target_compile_options(depth_aoti PRIVATE -Wall)
