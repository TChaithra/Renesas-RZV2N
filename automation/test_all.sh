#!/bin/sh
# Runs on the board as root. Shows every application on HDMI, one by one, and asks if it looked correct.
# ./test_all.sh                    all applications
# ./test_all.sh helmet_detection   only the named ones
cd "$(dirname "$0")" || exit 1
if pidof smartip_engine > /dev/null; then
    echo "smartip_engine is running and uses the camera. Stop it first, then run this again."
    exit 1
fi
# The device file alone is not enough: the ISP program must also run, or there is no picture.
isp_running() { pidof mali_iv021_isp-single.elf mali_iv021_isp.elf > /dev/null; }
if ! isp_running; then
    echo "Starting the MIPI camera (about 20 seconds)..."
    # setsid: keeps the ISP program alive after Ctrl+C and after this connection closes
    setsid /root/v4l2-init.sh < /dev/null > /tmp/v4l2-init.log 2>&1
    sleep 2
    if ! isp_running; then
        cat /tmp/v4l2-init.log
        echo "The camera did not start."
        exit 1
    fi
fi
if [ ! -e /dev/video0fr ] && [ ! -e /dev/video1fr ]; then
    echo "MIPI camera not found (/dev/video0fr). Run v4l2-init.sh first."
    exit 1
fi

[ $# -gt 0 ] || set -- intrusion_detection crowd_density_estimation occupancy_detection helmet_detection \
    person_detection_counting vehicle_color_type fire_smoke_detection fall_detection wrong_way_detection \
    anpr_v2n face_recognition
# A login shell sets these, a remote command does not. Without them the HDMI window cannot open.
[ -n "$XDG_RUNTIME_DIR" ] || export XDG_RUNTIME_DIR=/run/user/0
[ -n "$WAYLAND_DISPLAY" ] || [ ! -S /run/wayland-0 ] || export WAYLAND_DISPLAY=/run/wayland-0
trap : INT      # Ctrl+C stops the application, not this script
: > results.txt
for app in "$@"; do
    if [ ! -x "$app/$app" ]; then
        echo "NOT BUILT  $app" | tee -a results.txt
        continue
    fi
    case $app in
        anpr_v2n|face_recognition) stop="type q and press ENTER" ;;
        fire_smoke_detection|fall_detection|wrong_way_detection) stop="press Ctrl+C" ;;
        *) stop="press ENTER" ;;
    esac
    echo
    echo "=================================================="
    echo " $app        To stop: $stop"
    echo "=================================================="
    # /dev/tty: some applications make their input non-blocking, which must not affect this script
    (cd "$app" && exec "./$app" --gui < /dev/tty)
    code=$?
    printf 'Did %s look correct? (y = yes, n = no, q = stop testing): ' "$app"
    read -r answer < /dev/tty
    case $answer in
        y*|Y*) echo "GOOD       $app" >> results.txt ;;
        q*|Q*) break ;;
        *) echo "PROBLEM    $app (exit code $code)" >> results.txt ;;
    esac
    sleep 2
done
echo
echo "===== RESULTS ====="
cat results.txt
