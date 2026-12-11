#!/bin/bash
# Runs inside the Renesas SDK container. Compiles missing models, then builds every application in apps.txt.
# A failed application does not stop the others. Result: out/<program>/, logs/, summary.txt
cd "$(dirname "$0")/.." || exit 1
ROOT=$PWD
for v in SDK TVM_HOME TRANSLATOR QUANTIZER; do
    [ -n "${!v}" ] || { echo "[ERROR] $v is not set in the container."; exit 1; }
done
export PRODUCT=V2N
mkdir -p out logs
: > summary.txt

compile_model() { # onnx, output folder, input shape, input name
    [ -f "$2/deploy.so" ] && return 0
    local log=$ROOT/logs/model_$(basename "$1" .onnx).log
    echo "=== Compiling model $(basename "$1"). This takes several minutes."
    rm -rf "$2"
    if (cd /drp-ai_tvm/tutorials && python3 compile_onnx_model_quant.py "$ROOT/$1" -o "$ROOT/$2" \
            -t "$SDK" -d "$TRANSLATOR" -c "$QUANTIZER" -s "$3" -i "$4") > "$log" 2>&1 < /dev/null && [ -f "$2/deploy.so" ]; then
        rm -rf "$2/interpreter_out" "$2/input_0.bin"
        echo "OK      model $(basename "$1")" | tee -a summary.txt
    else
        rm -rf "$2"
        tail -15 "$log"
        echo "FAILED  model $(basename "$1")   (logs/$(basename "$log"))" | tee -a summary.txt
    fi
}

build_app() { # application folder
    local exe log
    exe=$(sed -nE 's/^set\(EXE_NAME ([a-z0-9_]+)\).*/\1/p' "$1/src/CMakeLists.txt")
    log=$ROOT/logs/$exe.log
    echo "=== Building $exe"
    rm -rf "$1/src/build" && mkdir "$1/src/build"
    if (cd "$1/src/build" && cmake -DCMAKE_TOOLCHAIN_FILE="$ROOT/$1/src/toolchain/runtime.cmake" .. \
            && make -j"$(nproc)") > "$log" 2>&1 < /dev/null && [ -f "$1/src/build/$exe" ]; then
        mkdir -p "out/$exe"
        cp -r "$1/exe_v2n/." "out/$exe/"
        cp "$1/src/build/$exe" "out/$exe/"
        echo "OK      $exe" | tee -a summary.txt
    else
        grep -E 'error|Error' "$log" | head -15
        echo "FAILED  $exe   (logs/$exe.log)" | tee -a summary.txt
    fi
}

compile_model roopini-mipi/renasas_fire/models/yolov8nfire.onnx \
              roopini-mipi/renasas_fire/exe_v2n/yolov8n_onnx 1,3,320,320 images
compile_model roopini-mipi/face_recognition_v2n/models/yolov5n-face.onnx \
              roopini-mipi/face_recognition_v2n/exe_v2n/yolov5face_onnx 1,3,640,640 input
while read -r app; do
    [ -n "$app" ] && build_app "$app"
done < automation/apps.txt
cp automation/test_all.sh out/
