#!/bin/bash
# Deletes all experiment VMs (and their disks). Bucket and BigQuery dataset are kept.
# Run only after the BigQuery row-count checks pass.
set -euo pipefail
cd "$(dirname "$0")/.."
source gcp/config.sh
gcloud config set project "$PROJECT" >/dev/null
gcloud compute instances delete dash-w1 dash-w2 dash-w3 dash-redis-a --zone "$ZONE_A" --quiet || true
gcloud compute instances delete dash-redis-b --zone "$ZONE_B" --quiet || true
echo "VMs deleted. Staged files remain in $BUCKET (delete with: gcloud storage rm -r $BUCKET/** once exported)."
