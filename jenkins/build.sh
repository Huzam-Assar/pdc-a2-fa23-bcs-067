#!/usr/bin/env bash
# Jenkins Freestyle "Execute shell" build step - PDC Assignment-2, FA23-BCS-067
# Needs (Jenkins Credentials -> "Use secret text(s) or file(s)" bindings):
#   KAGGLE_USERNAME / KAGGLE_KEY   (Username+password credential "kaggle-api")
#   DOCKER_USER     / DOCKER_TOKEN (Username+password credential "dockerhub")
set -euo pipefail
export PATH="$PATH:/opt/kaggle-venv/bin"
# new-style Kaggle tokens (KGAT_...) are read from KAGGLE_API_TOKEN
case "${KAGGLE_KEY:-}" in KGAT_*) export KAGGLE_API_TOKEN="$KAGGLE_KEY"; unset KAGGLE_KEY ;; esac

ROLL=fa23-bcs-067
IMAGE="${DOCKER_USER}/${ROLL}-food101"
BATCH_DS="${KAGGLE_USERNAME}/${ROLL}-batches"
CKPT_DS="${KAGGLE_USERNAME}/${ROLL}-checkpoint"
KERNEL="${KAGGLE_USERNAME}/pdc-a2-${ROLL}-train"
APP_PORT=8000
APP_URL="${APP_URL:-http://localhost:${APP_PORT}}"
WORK="$WORKSPACE/_build"
rm -rf "$WORK"; mkdir -p "$WORK"/{batch,kernel,out,ckpt}

# ---------------------------------------------------------------- (1) new batch?
BATCH=$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ | grep -E '\.csv$' | tail -n1 || true)
if [ -z "$BATCH" ]; then
  echo "No new/changed batch file under data/ in the latest commit - nothing to do."
  exit 0
fi
BATCH_NAME=$(basename "$BATCH" .csv)
echo "New batch: $BATCH ($(($(wc -l < "$BATCH") - 1)) rows)"

cp "$BATCH" "$WORK/batch/"
cat > "$WORK/batch/dataset-metadata.json" <<EOF
{"title": "${ROLL}-batches", "id": "${BATCH_DS}", "licenses": [{"name": "CC0-1.0"}]}
EOF
kaggle datasets version -p "$WORK/batch" -m "${BATCH_NAME} (build ${BUILD_NUMBER})"
echo "Waiting for dataset ${BATCH_DS} to be ready..."
for i in $(seq 1 60); do
  ST=$(kaggle datasets status "$BATCH_DS" 2>&1 | tail -n1)
  echo "  dataset status: $ST"
  [[ "$ST" == *ready* ]] && break
  sleep 10
done
[[ "$ST" == *ready* ]] || { echo "Dataset never became ready"; exit 1; }

# ---------------------------------------------------------------- (2) start retraining on Kaggle (T4 x2)
cp kaggle/train.py "$WORK/kernel/"
sed "s#KAGGLE_USER#${KAGGLE_USERNAME}#g" kaggle/kernel-metadata.json > "$WORK/kernel/kernel-metadata.json"
kaggle kernels push -p "$WORK/kernel" --accelerator NvidiaTeslaT4

# ---------------------------------------------------------------- (3) poll (55 min timeout: inside the grader's 60 min window)
DEADLINE=$(( $(date +%s) + 55*60 ))
sleep 30
while true; do
  ST=$(kaggle kernels status "$KERNEL" 2>&1 | tail -n1)
  echo "  $(date +%H:%M:%S) kernel status: $ST"
  case "$ST" in
    *complete*|*COMPLETE*) break ;;
    *error*|*ERROR*|*cancel*|*CANCEL*) echo "Kaggle run failed"; kaggle kernels output "$KERNEL" -p "$WORK/out" || true; cat "$WORK/out"/*.log 2>/dev/null | tail -n 50 || true; exit 1 ;;
  esac
  [ "$(date +%s)" -gt "$DEADLINE" ] && { echo "Timeout: Kaggle run took more than 55 minutes"; exit 1; }
  sleep 30
done

# ---------------------------------------------------------------- (4) download model.pt + metrics.json
kaggle kernels output "$KERNEL" -p "$WORK/out"
test -f "$WORK/out/model.pt" && test -f "$WORK/out/metrics.json"
grep -E "GPU count|TEST TOP-1" "$WORK/out/"*.log 2>/dev/null || true
# tag the model with this build
python3 - "$WORK/out/metrics.json" "build-${BUILD_NUMBER}" <<'PY'
import json, sys
p, v = sys.argv[1], sys.argv[2]
m = json.load(open(p)); m["model_version"] = v
json.dump(m, open(p, "w"), indent=2); print(json.dumps(m))
PY

# ---------------------------------------------------------------- gate
NEW_ACC=$(python3 -c "import json;print(json.load(open('$WORK/out/metrics.json'))['accuracy'])")
CUR_ACC=$(curl -s --max-time 10 "$APP_URL/accuracy" | python3 -c "import sys,json;print(json.load(sys.stdin)['accuracy'])" 2>/dev/null || echo 0)
echo "New model accuracy: $NEW_ACC | running app accuracy: $CUR_ACC"

if python3 -c "import sys; sys.exit(0 if float('$NEW_ACC') > float('$CUR_ACC') else 1)"; then
  # save as new checkpoint version on Kaggle
  cp "$WORK/out/model.pt" "$WORK/out/metrics.json" "$WORK/ckpt/"
  cat > "$WORK/ckpt/dataset-metadata.json" <<EOF
{"title": "${ROLL}-checkpoint", "id": "${CKPT_DS}", "licenses": [{"name": "CC0-1.0"}]}
EOF
  kaggle datasets version -p "$WORK/ckpt" -m "build-${BUILD_NUMBER} acc=${NEW_ACC}"

  # build + push image
  mkdir -p artifacts && cp "$WORK/out/model.pt" "$WORK/out/metrics.json" artifacts/
  echo "$DOCKER_TOKEN" | docker login -u "$DOCKER_USER" --password-stdin
  docker build -t "$IMAGE:latest" -t "$IMAGE:build-${BUILD_NUMBER}" .
  docker push "$IMAGE:latest"
  docker push "$IMAGE:build-${BUILD_NUMBER}"

  # replace the running container
  docker rm -f food101 || true
  docker run -d --restart always --name food101 -p ${APP_PORT}:8000 "$IMAGE:latest"
  for i in $(seq 1 30); do curl -sf "$APP_URL/accuracy" && break; sleep 5; done
  echo
  echo "model deployed"
else
  echo "model rejected"
fi
