#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Download the evaluation data that is too large to ship: the Medical Segmentation Decathlon Task09_Spleen archive
# (CC-BY-SA 4.0, about 1.5 GB), sha256-checked, into ${MEDSAM_SAMPLES:-$HOME/.cache/tt_medsam/samples}, and unpack it.
# test_e2e_device.py and the eval scripts read it through MEDSAM_DATA=<that dir>. The two slices the tests and the
# server smoke need are already shipped in code/tt_medsam/samples/.
set -euo pipefail
DEST="${MEDSAM_SAMPLES:-$HOME/.cache/tt_medsam/samples}"
mkdir -p "$DEST"
sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }

fetch() {  # fetch <url> <sha256> <file name>
  local url="$1" sum="$2" name="$3"
  if [ -f "$DEST/$name" ] && [ "$(sha256 "$DEST/$name")" = "$sum" ]; then
    echo "ok      $name"; return
  fi
  curl -fL --retry 3 -o "$DEST/$name.part" "$url"
  [ "$(sha256 "$DEST/$name.part")" = "$sum" ] || { echo "sha256 mismatch: $name" >&2; exit 1; }
  mv "$DEST/$name.part" "$DEST/$name"; echo "fetched $name"
}

fetch https://msd-for-monai.s3-us-west-2.amazonaws.com/Task09_Spleen.tar \
      dfeba347daae4fb08c38f4d243ab606b28b91b206ffc445ec55c35489fa65e60 Task09_Spleen.tar
[ -d "$DEST/Task09_Spleen" ] || tar -xf "$DEST/Task09_Spleen.tar" -C "$DEST"
echo "MEDSAM_DATA=$DEST"
