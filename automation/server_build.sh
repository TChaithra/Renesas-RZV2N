#!/bin/bash
# Runs on the build server with sudo. Arguments: container name.
set -e
C=$1
HERE=$(cd "$(dirname "$0")/.." && pwd)
WORK=/drp-ai_tvm/data/$(basename "$HERE")      # own folder, nothing else in data/ is touched
docker start "$C" > /dev/null
docker exec "$C" rm -rf "$WORK"
docker cp "$HERE" "$C:$WORK"
docker exec -t "$C" bash -ic "bash $WORK/automation/container_build.sh"
rm -rf "$HERE/result" && mkdir "$HERE/result"
for item in out logs summary.txt; do
    docker cp "$C:$WORK/$item" "$HERE/result/"
done
docker exec "$C" rm -rf "$WORK"
chown -R "$SUDO_UID:$SUDO_GID" "$HERE/result"
