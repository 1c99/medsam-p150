#!/usr/bin/env bash
# Run a python command inside the ttsim VM with this repo on PYTHONPATH.
#   code/scripts/sim.sh code/scripts/run_e2e.py --profile fast
#   code/scripts/sim.sh -m pytest code/tt_medsam/tests/test_pcc_device.py
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
WS="$(cd "$REPO/../.." && pwd)"   # the workspace that holds ports/, env/ and data/; mounted at the same path in the VM
export PATH="${TTSIM_BIN:-$WS/env/sim-arm64/bin}:$PATH"
CKPT="${MEDSAM_CKPT:-$WS/data/medsam-p150/weights/official/MedSAM/medsam_vit_b.pth}"
ARGS=$(printf '%q ' "$@")
FWD=$(env | grep -E '^MEDSAM_TT_[A-Z_]+=' | sed 's/^/export /; s/$/;/' | tr '\n' ' ' || true)
exec limactl shell ttsim-arm64 bash -lc "source ~/ttsim-env.sh; cd '$REPO'; $FWD \
  export PYTHONPATH='$REPO/code:$REPO/.vm-site':\$PYTHONPATH MEDSAM_CKPT='$CKPT' PYTHONUNBUFFERED=1 TT_LOGGER_LEVEL=${TT_LOGGER_LEVEL:-Warn}; python $ARGS"
