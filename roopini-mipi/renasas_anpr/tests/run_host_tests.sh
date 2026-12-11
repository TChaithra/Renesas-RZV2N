#!/usr/bin/env bash
set -euo pipefail

test_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_dir="$(cd "${test_dir}/.." && pwd)"
build_dir="${test_dir}/build"
mkdir -p "${build_dir}"

g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic \
    $(pkg-config --cflags opencv4) -I"${root_dir}/src" \
    "${test_dir}/test_postprocess.cpp" \
    "${root_dir}/src/yolo.cpp" "${root_dir}/src/tracker.cpp" \
    "${root_dir}/src/stabilizer.cpp" \
    -o "${build_dir}/test_postprocess" $(pkg-config --libs opencv4)
"${build_dir}/test_postprocess"

python_bin="${PYTHON:-python3}"
"${python_bin}" "${test_dir}/test_pipeline_onnx.py" \
    "${root_dir}/models/yolo26n_vehicle_detection_640.onnx" \
    "${root_dir}/models/yolo26n_plate_detection_224.onnx" \
    "${root_dir}/models/cct.onnx" \
    "${root_dir}/../anpr-main/anpr.mp4"

"${python_bin}" "${root_dir}/tools/validate_onnx.py" vehicle \
    "${root_dir}/models/yolo26n_vehicle_detection_640.onnx"
"${python_bin}" "${root_dir}/tools/validate_onnx.py" plate \
    "${root_dir}/models/yolo26n_plate_detection_224.onnx"
"${python_bin}" "${root_dir}/tools/validate_onnx.py" cct \
    "${root_dir}/models/cct.onnx"
