#!/usr/bin/env bash
set -euo pipefail

test_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
build_dir="${test_dir}/build"
mkdir -p "${build_dir}"

g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic \
    $(pkg-config --cflags opencv4) \
    -I"${test_dir}/../src" \
    "${test_dir}/test_postprocess.cpp" \
    "${test_dir}/../src/yolov8.cpp" \
    "${test_dir}/../src/tracker.cpp" \
    -o "${build_dir}/test_postprocess" \
    $(pkg-config --libs opencv4)

"${build_dir}/test_postprocess"

g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic \
    $(pkg-config --cflags opencv4) \
    -I"${test_dir}/../src" \
    "${test_dir}/test_model_integration.cpp" \
    "${test_dir}/../src/yolov8.cpp" \
    -o "${build_dir}/test_model_integration" \
    $(pkg-config --libs opencv4)

"${build_dir}/test_model_integration" \
    "${test_dir}/../models/yolov8n.onnx" \
    "${test_dir}/../../wrong/wrong_way.mp4"
