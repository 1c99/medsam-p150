#!/usr/bin/env bash
# The first hour on a p150: fill the card's speed table. Runs on p150; not yet run (no card was available).
#   packaging/p150_first_hour.sh [fast|accurate]
# Needs the package installed with its test extra (PYTHON.md) and the weights reachable (MEDSAM_WEIGHTS_DIR or the
# pinned Hugging Face revision). Writes packaging/evidence/speed/p150_<profile>.jsonl plus a log per part, and prints
# the table to paste into tt-model.yaml (card:). Port 20000 must be free. Env: PORT, OUT (output dir), HEALTH_TRIES
# (seconds to wait for /health, default 600).
set -euo pipefail
PROFILE="${1:-fast}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${OUT:-$REPO/packaging/evidence/speed}"
JSONL="$OUT/p150_$PROFILE.jsonl"
PORT="${PORT:-20000}"
HEALTH_TRIES="${HEALTH_TRIES:-600}"
mkdir -p "$OUT"
if [ -n "${TT_METAL_SIMULATOR:-}" ]; then
  echo "TT_METAL_SIMULATOR is set: this script is for a p150; use --decoder-only on ttsim" >&2
  exit 2
fi
cd "$REPO"
export PYTHONPATH="$REPO/code${PYTHONPATH:+:$PYTHONPATH}"
ST=code/scripts/speed_table.py

echo "== device: traced encoder and decoder, bitwise vs untraced"
python "$ST" --part device --profile "$PROFILE" --iters 50 --out "$JSONL" 2>&1 | tee "$OUT/p150_${PROFILE}_device.log"

echo "== python: warm model(image, [box])"
python "$ST" --part python --profile "$PROFILE" --iters 20 --out "$JSONL" 2>&1 | tee "$OUT/p150_${PROFILE}_python.log"

echo "== served: POST /predict against uvicorn on port $PORT"
MEDSAM_BACKEND=tt MEDSAM_PROFILE="$PROFILE" python -m uvicorn tt_medsam.server.app:app --host 127.0.0.1 --port "$PORT" \
  > "$OUT/p150_${PROFILE}_server.log" 2>&1 &
SERVER=$!
trap 'kill "$SERVER" 2>/dev/null || true' EXIT
healthy=0
for _ in $(seq 1 "$HEALTH_TRIES"); do
  curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && { healthy=1; break; }
  kill -0 "$SERVER" 2>/dev/null || { echo "server exited; see $OUT/p150_${PROFILE}_server.log" >&2; exit 1; }
  sleep 1
done
if [ "$healthy" != 1 ]; then
  echo "server not healthy after $HEALTH_TRIES s; see $OUT/p150_${PROFILE}_server.log" >&2
  exit 1
fi
python "$ST" --part served --profile "$PROFILE" --iters 40 --url "http://127.0.0.1:$PORT" --out "$JSONL" 2>&1 \
  | tee "$OUT/p150_${PROFILE}_served.log"

echo "== table (paste into tt-model.yaml card:, then re-render with the checker)"
python "$ST" --render "$JSONL" --profile "$PROFILE"
