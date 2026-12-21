#!/bin/bash
# Phase 2 (E2a, E2b). Run in Cloud Shell after E1 finishes:  bash gcp/switch_to_e2.sh
# Stops dash-redis-b (frees 2 vCPUs) and adds dash-w2, dash-w3: w1-w3 + redis-a = 8 vCPUs.
set -euo pipefail
cd "$(dirname "$0")/.."
source gcp/config.sh
gcloud config set project "$PROJECT" >/dev/null
gcloud compute instances stop dash-redis-b --zone "$ZONE_B" --quiet || true
for n in dash-w2 dash-w3; do
  if gcloud compute instances describe "$n" --zone "$ZONE_A" >/dev/null 2>&1; then
    gcloud compute instances start "$n" --zone "$ZONE_A" --quiet
  else
    gcloud compute instances create "$n" --zone "$ZONE_A" --machine-type "$MT" \
      --image-family=debian-12 --image-project=debian-cloud --boot-disk-size=20GB \
      --scopes=cloud-platform --metadata-from-file=startup-script=gcp/startup.sh \
      --metadata=dash-role=worker,dash-user="$DASH_USER",dash-bucket="$BUCKET",dash-branch="$BRANCH",dash-nov-gcs="$NOV_GCS",dash-pubkey="$(cat "$KEY.pub")"
  fi
done
bash gcp/wait_ready.sh dash-w2 "$ZONE_A" dash-w3 "$ZONE_A"
gcloud compute ssh dash-w1 --zone "$ZONE_A" --command \
  'for h in dash-w2 dash-w3; do ssh -o StrictHostKeyChecking=no -o BatchMode=yes $h "hostname; head -4 ~/verify_original75.json"; done'
gcloud compute ssh dash-w1 --zone "$ZONE_A" --command "sudo systemctl stop redis-server"  # L0 Redis unused in E2
echo "E2 ready."
