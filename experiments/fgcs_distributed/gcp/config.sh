# Shared settings for the gcp/*.sh scripts. Edit PROJECT if it changes.
PROJECT=project-23668b40-6e48-43ee-8c6
REGION=europe-west2
ZONE_A=${ZONE_A:-europe-west2-a}          # workers + dash-redis-a (L0, L1)
ZONE_B=${ZONE_B:-europe-west2-b}          # dash-redis-b (L2: other zone, same region)
MT=n2-standard-2              # fixed machine type for every VM
BUCKET=gs://${PROJECT}-dash-dist
DATASET=dash_dist
BRANCH=fgcs-distributed-v2   # dash-bound-state branch cloned on every VM
NOV_GCS=gs://dash-fgcs-dataset-2026/btcusdt_2   # November 2025 archive (2,438 files), verified by hash
DASH_USER=$(whoami)           # the user gcloud compute ssh logs in as
KEY=$HOME/.ssh/dash_internal  # internal key: dash-w1 -> other VMs only
