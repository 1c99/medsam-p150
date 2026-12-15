#!/usr/bin/env bash
# Start a python command inside the ttsim VM, detached (setsid nohup), so it survives a dropped
# limactl session or a lost agent. Output goes to <log dir>/<name>.log, the exit code to <name>.log.exit, written by
# the launcher itself after python returns. The log dir is MEDSAM_LOG_DIR (absolute), default eval/sim/logs.
# A log without its .exit file is a run in flight or a dead run, never a result.
#   code/scripts/sim_detached.sh e2e_fast code/scripts/run_e2e.py --profile fast
#   MEDSAM_RUN_DIR=/home/<guest>/medsam-at-abc123 code/scripts/sim_detached.sh ...   # run a VM-local clone at a fixed commit
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
NAME="$1"; shift
RUN="${MEDSAM_RUN_DIR:-$REPO}"
LOG="${MEDSAM_LOG_DIR:-$REPO/eval/sim/logs}/$NAME.log"
mkdir -p "$(dirname "$LOG")"
[ -e "$LOG.exit" ] || [ ! -e "$LOG" ] || { echo "$LOG exists without .exit: in flight or dead; move it aside first" >&2; exit 1; }
rm -f "$LOG.exit"
WS="$(cd "$REPO/../.." && pwd)"   # the workspace that holds ports/, env/ and data/; mounted at the same path in the VM
export PATH="${TTSIM_BIN:-$WS/env/sim-arm64/bin}:$PATH"
CKPT="${MEDSAM_CKPT:-$WS/data/medsam-p150/weights/official/MedSAM/medsam_vit_b.pth}"
ARGS=$(printf '%q ' "$@")
FWD=$(env | grep -E '^MEDSAM_TT_[A-Z_]+=' | sed 's/^/export /; s/$/;/' | tr '\n' ' ' || true)
CMD="source ~/ttsim-env.sh; cd '$RUN'; $FWD export PYTHONPATH='$RUN/code:$REPO/.vm-site':\$PYTHONPATH MEDSAM_CKPT='$CKPT' PYTHONUNBUFFERED=1 TT_LOGGER_LEVEL=${TT_LOGGER_LEVEL:-Warn}; python $ARGS"
limactl shell ttsim-arm64 bash -lc "setsid nohup bash -lc $(printf '%q' "$CMD > '$LOG' 2>&1; echo \$? > '$LOG.exit'") > /dev/null 2>&1 < /dev/null &"
echo "started $NAME -> $LOG"
