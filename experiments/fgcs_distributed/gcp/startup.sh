#!/bin/bash
# VM startup script (runs as root on first boot). Role comes from instance metadata.
set -euo pipefail
[ -f /opt/dash-ready ] && exit 0
md() { curl -sf -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1"; }
ROLE=$(md dash-role); U=$(md dash-user); BUCKET=$(md dash-bucket); BRANCH=$(md dash-branch); NOV=$(md dash-nov-gcs); PUB=$(md dash-pubkey)

export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -y -q redis-server python3-venv python3-pip git unzip tmux chrony

# Identical Redis settings on every VM: no persistence, no eviction, internal network only
# (the default VPC firewall does not expose 6379 externally).
cat >> /etc/redis/redis.conf <<'EOF'
bind 0.0.0.0
protected-mode no
save ""
appendonly no
maxmemory-policy noeviction
EOF
systemctl restart redis-server

id "$U" >/dev/null 2>&1 || useradd -m -s /bin/bash "$U"
H=$(getent passwd "$U" | cut -d: -f6)
install -d -m 700 -o "$U" -g "$U" "$H/.ssh"
echo "$PUB" >> "$H/.ssh/authorized_keys"
chown "$U:$U" "$H/.ssh/authorized_keys"; chmod 600 "$H/.ssh/authorized_keys"

if [ "$ROLE" = "worker" ]; then
  sudo -u "$U" -H bash -s <<EOF
set -euo pipefail
cd ~
python3 -m venv venv
venv/bin/pip install -q --upgrade pip
# All workers get identical package versions: the first worker writes a lock file
# to the bucket, later workers install from it.
if gcloud storage cp $BUCKET/code/requirements.lock req.lock 2>/dev/null; then
  venv/bin/pip install -q -r req.lock --extra-index-url https://download.pytorch.org/whl/cpu
else
  venv/bin/pip install -q scikit-learn==1.6.1 xgboost numpy pandas pyarrow "redis>=4.5" psutil joblib boto3 scipy
  venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu
  venv/bin/pip freeze > req.lock
  gcloud storage cp req.lock $BUCKET/code/requirements.lock
fi
[ -d dash-bound-state ] || git clone -q --depth 1 -b $BRANCH https://github.com/swk99/dash-bound-state.git
X=dash-bound-state/experiments/fgcs_distributed
# original75: public copy in swk99/dash-jss (sparse checkout, inputs only)
[ -d dash-jss ] || git clone -q --depth 1 --filter=blob:none --sparse https://github.com/swk99/dash-jss.git
git -C dash-jss sparse-checkout set revision-2026-10/inputs/original75
mkdir -p data && rm -rf data/original75 && cp -r dash-jss/revision-2026-10/inputs/original75 data/
# november2025: from the GCS copy of btcusdt_2.zip
# Each dataset is verified separately; dist_worker.py refuses a dataset whose check did not pass.
venv/bin/python \$X/verify_inputs.py dash-bound-state data/original75 original75 > ~/verify_original75.json
mkdir -p data/november2025
if gcloud storage rsync --recursive "$NOV" data/november2025; then
  venv/bin/python \$X/verify_inputs.py dash-bound-state data/november2025 november2025 > ~/verify_november2025.json || true
else
  echo '{"error": "could not copy November data from $NOV"}' > ~/verify_november2025.json
fi
EOF
fi
[ "$ROLE" = "redis" ] || [ "$(hostname)" = "dash-w1" ] || systemctl disable --now redis-server
touch /opt/dash-ready
