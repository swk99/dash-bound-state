#!/bin/bash
# Phase 1 (E1). Run in Cloud Shell from experiments/fgcs_distributed:  bash gcp/setup_e1.sh
# Creates bucket + dataset, then dash-w1, dash-redis-a (zone A), dash-redis-b (zone B): 6 vCPUs.
set -euo pipefail
cd "$(dirname "$0")/.."
source gcp/config.sh
gcloud config set project "$PROJECT" >/dev/null
gcloud services enable compute.googleapis.com bigquery.googleapis.com storage.googleapis.com

gcloud storage buckets describe "$BUCKET" >/dev/null 2>&1 || \
  gcloud storage buckets create "$BUCKET" --location="$REGION" --uniform-bucket-level-access
bq --location="$REGION" show "$DATASET" >/dev/null 2>&1 || bq --location="$REGION" mk -d "$DATASET"

[ -f "$KEY" ] || ssh-keygen -q -t ed25519 -N "" -C dash-internal -f "$KEY"

# Allow Redis only from inside the VPC (default-allow-internal usually covers this already).
gcloud compute firewall-rules describe dash-redis-internal >/dev/null 2>&1 || \
  gcloud compute firewall-rules create dash-redis-internal --network=default \
    --allow=tcp:6379 --source-ranges=10.128.0.0/9

create() {  # name zone role
  gcloud compute instances describe "$1" --zone "$2" >/dev/null 2>&1 && return 0
  gcloud compute instances create "$1" --zone "$2" --machine-type "$MT" \
    --image-family=debian-12 --image-project=debian-cloud --boot-disk-size=20GB \
    --scopes=cloud-platform --metadata-from-file=startup-script=gcp/startup.sh \
    --metadata=dash-role="$3",dash-user="$DASH_USER",dash-bucket="$BUCKET",dash-branch="$BRANCH",dash-nov-gcs="$NOV_GCS",dash-pubkey="$(cat "$KEY.pub")"
}
create dash-redis-a "$ZONE_A" redis
create dash-redis-b "$ZONE_B" redis
create dash-w1 "$ZONE_A" worker

bash gcp/wait_ready.sh dash-redis-a "$ZONE_A" dash-redis-b "$ZONE_B" dash-w1 "$ZONE_A"
# dash-w1 runs the coordinator: give it the internal key to reach the other VMs.
gcloud compute scp --zone "$ZONE_A" "$KEY" dash-w1:~/.ssh/id_ed25519
gcloud compute ssh dash-w1 --zone "$ZONE_A" --command 'chmod 600 ~/.ssh/id_ed25519; cat ~/verify_original75.json ~/verify_november2025.json'
# Short names may not resolve across zones; pin the Redis hosts' internal IPs on dash-w1.
IPA=$(gcloud compute instances describe dash-redis-a --zone "$ZONE_A" --format='value(networkInterfaces[0].networkIP)')
IPB=$(gcloud compute instances describe dash-redis-b --zone "$ZONE_B" --format='value(networkInterfaces[0].networkIP)')
gcloud compute ssh dash-w1 --zone "$ZONE_A" --command \
  "grep -q dash-redis-b /etc/hosts || printf '%s dash-redis-a\n%s dash-redis-b\n' $IPA $IPB | sudo tee -a /etc/hosts"
echo "E1 ready. Next: gcloud compute ssh dash-w1 --zone $ZONE_A   (then see README step 3)"
