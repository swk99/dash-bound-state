#!/bin/bash
# Usage: wait_ready.sh NAME ZONE [NAME ZONE ...]   waits until each VM's startup script finished.
set -euo pipefail
while [ $# -ge 2 ]; do
  n=$1; z=$2; shift 2
  for i in $(seq 1 90); do  # up to ~30 min
    if gcloud compute ssh "$n" --zone "$z" --quiet --command 'test -f /opt/dash-ready' 2>/dev/null; then
      echo "$n ready"; continue 2
    fi
    sleep 20
  done
  echo "$n not ready after 30 min. Check: gcloud compute instances get-serial-port-output $n --zone $z" >&2
  exit 1
done
