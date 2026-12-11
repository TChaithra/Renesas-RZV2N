#!/bin/bash
# Build all MIPI applications on the server, copy them to the board and test them.
#   ./automate.sh build     build everything, result in board_files/
#   ./automate.sh deploy    copy board_files/ to the board
#   ./automate.sh test      run the applications on the board one by one
SERVER=${SERVER:-admin1@192.168.1.82}
CONTAINER=${CONTAINER:-rzv2n_ai_sdk_container}
BOARD=${BOARD:-root@192.168.1.20}
BOARD_DIR=/home/weston/mipi
REMOTE=chaithra_mipi_build      # folder in the server's home directory

set -eo pipefail
cd "$(dirname "$0")"
# One shared connection, so each password is asked only once
CTL=$(mktemp -d)
SSH=(ssh -o ControlMaster=auto -o "ControlPath=$CTL/%C" -o ControlPersist=yes -o ServerAliveInterval=30)
HOST=
cleanup() {
    [ -z "$HOST" ] || "${SSH[@]}" -O exit "$HOST" 2> /dev/null || true
    rm -rf "$CTL"
}
trap cleanup EXIT

case $1 in
build)
    HOST=$SERVER
    echo "[1/3] Copying the code to $SERVER (server password)"
    "${SSH[@]}" "$SERVER" "rm -rf $REMOTE && mkdir $REMOTE"
    tar cz --exclude=src/build automation mipi/R0[2-7]_* roopini-mipi | "${SSH[@]}" "$SERVER" "tar xz -C $REMOTE"
    echo "[2/3] Building in $CONTAINER (sudo password)"
    "${SSH[@]}" -t "$SERVER" "sudo bash $REMOTE/automation/server_build.sh $CONTAINER"
    echo "[3/3] Copying the result back"
    rm -rf board_files build_logs && mkdir board_files build_logs
    "${SSH[@]}" "$SERVER" "tar cz -C $REMOTE/result/out ." | tar xz -C board_files
    "${SSH[@]}" "$SERVER" "tar cz -C $REMOTE/result logs summary.txt" | tar xz -C build_logs
    "${SSH[@]}" "$SERVER" "rm -rf $REMOTE"
    # Keep newly compiled models, so the next build skips them
    keep() { [ ! -f "$1/deploy.so" ] || [ -e "$2" ] || cp -r "$1" "$2"; }
    keep board_files/fire_smoke_detection/yolov8n_onnx roopini-mipi/renasas_fire/exe_v2n/yolov8n_onnx
    keep board_files/face_recognition/yolov5face_onnx roopini-mipi/face_recognition_v2n/exe_v2n/yolov5face_onnx
    echo
    echo "===== BUILD SUMMARY ====="
    cat build_logs/summary.txt
    ;;
deploy)
    [ -f board_files/test_all.sh ] || { echo "Run ./automate.sh build first."; exit 1; }
    HOST=$BOARD
    "${SSH[@]}" "$BOARD" "mkdir -p $BOARD_DIR && df -h $BOARD_DIR"
    echo "Copying $(du -sh board_files | cut -f1) to $BOARD:$BOARD_DIR"
    tar c -C board_files . | "${SSH[@]}" "$BOARD" "tar x -C $BOARD_DIR"
    echo "DONE. Next: ./automate.sh test"
    ;;
test)
    shift
    HOST=$BOARD
    "${SSH[@]}" "$BOARD" "cat > $BOARD_DIR/test_all.sh" < automation/test_all.sh
    "${SSH[@]}" -t "$BOARD" "sh $BOARD_DIR/test_all.sh $*"
    ;;
*)
    sed -n '2,5s/^# *//p' "$0"
    exit 1
    ;;
esac
