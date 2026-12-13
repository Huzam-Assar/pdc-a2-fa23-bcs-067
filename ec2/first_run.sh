#!/usr/bin/env bash
# Part-I, run ONCE on the EC2 VM (as ubuntu) from the repo folder:
#   export KAGGLE_USERNAME=... KAGGLE_KEY=... DOCKER_USER=... DOCKER_TOKEN=...
#   bash ec2/first_run.sh
# Creates the two private Kaggle datasets, runs the first training (T4 x2, ~60 min),
# downloads model.pt + metrics.json, saves them as the first checkpoint,
# builds/pushes the Docker image (:latest and :build-0) and starts the app on port 8000.
set -euo pipefail
: "${KAGGLE_USERNAME:?}" "${KAGGLE_KEY:?}" "${DOCKER_USER:?}" "${DOCKER_TOKEN:?}"
ROLL=fa23-bcs-067
KERNEL="${KAGGLE_USERNAME}/pdc-a2-${ROLL}-train"
IMAGE="${DOCKER_USER}/${ROLL}-food101"
# new-style Kaggle tokens (KGAT_...) are read from KAGGLE_API_TOKEN
case "${KAGGLE_KEY:-}" in KGAT_*) export KAGGLE_API_TOKEN="$KAGGLE_KEY"; unset KAGGLE_KEY ;; esac
W=$(mktemp -d)

for ds in batches checkpoint; do
  mkdir -p "$W/$ds"
  echo "placeholder - created by first_run.sh" > "$W/$ds/README.txt"
  echo "{\"title\": \"${ROLL}-${ds}\", \"id\": \"${KAGGLE_USERNAME}/${ROLL}-${ds}\", \"licenses\": [{\"name\": \"CC0-1.0\"}]}" > "$W/$ds/dataset-metadata.json"
  kaggle datasets create -p "$W/$ds" || echo "(dataset ${ds} probably exists already)"
done
for ds in batches checkpoint; do
  until kaggle datasets status "${KAGGLE_USERNAME}/${ROLL}-${ds}" | grep -q ready; do sleep 10; done
done

mkdir -p "$W/kernel"; cp kaggle/train.py "$W/kernel/"
sed "s#KAGGLE_USER#${KAGGLE_USERNAME}#g" kaggle/kernel-metadata.json > "$W/kernel/kernel-metadata.json"
# if a run is already queued/running/finished on Kaggle (e.g. started from the web UI), just wait for it
PRE=$(kaggle kernels status "$KERNEL" 2>/dev/null | tail -n1 || true)
case "$PRE" in
  *QUEUED*|*RUNNING*|*COMPLETE*) echo "Kaggle run already exists ($PRE) - not pushing again" ;;
  *) kaggle kernels push -p "$W/kernel" --accelerator NvidiaTeslaT4 ;;
esac
sleep 60
while true; do
  ST=$(kaggle kernels status "$KERNEL" | tail -n1); echo "$(date +%H:%M) $ST"
  [[ "$ST" == *COMPLETE* || "$ST" == *complete* ]] && break
  [[ "$ST" == *ERROR* || "$ST" == *error* || "$ST" == *CANCEL* ]] && { echo FAILED; exit 1; }
  sleep 60
done
mkdir -p artifacts
kaggle kernels output "$KERNEL" -p artifacts
python3 - <<'PY'
import json; p="artifacts/metrics.json"; m=json.load(open(p)); m["model_version"]="build-0"; json.dump(m,open(p,"w"),indent=2); print(m)
PY
cp artifacts/model.pt artifacts/metrics.json "$W/checkpoint/"
kaggle datasets version -p "$W/checkpoint" -m "first model (Part-I)"

echo "$DOCKER_TOKEN" | docker login -u "$DOCKER_USER" --password-stdin
docker build -t "$IMAGE:latest" -t "$IMAGE:build-0" .
docker push "$IMAGE:latest" && docker push "$IMAGE:build-0"
docker rm -f food101 2>/dev/null || true
docker run -d --restart always --name food101 -p 8000:8000 "$IMAGE:latest"
sleep 20; curl -s localhost:8000/accuracy; echo
