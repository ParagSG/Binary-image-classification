#!/usr/bin/env bash
# Post-deploy smoke test (M4.3). Calls the health endpoint and one prediction
# call; exits non-zero (failing the CD pipeline) if either check fails.
set -euo pipefail

HOST="${1:-http://localhost:8000}"
SAMPLE_IMAGE="${2:-sample.jpg}"
MAX_RETRIES=10
SLEEP_SECS=3

echo "== Smoke test against $HOST =="

echo "-- Waiting for service to become healthy --"
attempt=0
until curl -sf "$HOST/health" > /tmp/health_response.json; do
  attempt=$((attempt + 1))
  if [ "$attempt" -ge "$MAX_RETRIES" ]; then
    echo "FAIL: /health did not become reachable after $MAX_RETRIES attempts"
    exit 1
  fi
  sleep "$SLEEP_SECS"
done

if ! grep -q '"status":"ok"' /tmp/health_response.json; then
  echo "FAIL: /health did not report status=ok"
  cat /tmp/health_response.json
  exit 1
fi
echo "PASS: /health ok"
cat /tmp/health_response.json

echo "-- Checking /version --"
curl -sf "$HOST/version"
echo ""

if [ ! -f "$SAMPLE_IMAGE" ]; then
  echo "Generating sample image for prediction smoke test..."
  python3 scripts/gen_sample_image.py --out "$SAMPLE_IMAGE"
fi

echo "-- Checking /predict --"
status=$(curl -s -o /tmp/predict_response.json -w "%{http_code}" -X POST "$HOST/predict" -F "file=@${SAMPLE_IMAGE};type=image/jpeg")
if [ "$status" != "200" ]; then
  echo "FAIL: /predict returned status $status"
  cat /tmp/predict_response.json
  exit 1
fi
echo "PASS: /predict ok"
cat /tmp/predict_response.json
echo ""
echo "== Smoke tests passed =="
