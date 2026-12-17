#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Quickstart: the model card's Python snippet on the shipped sample.

    pip install -e .                                   # once, from the repo root (tt backend: on top of tt-metal's env)
    python examples/quickstart.py                      # tt backend, profile from MEDSAM_PROFILE, else fast
    python examples/quickstart.py --backend cpu_fp32   # the fp32 CPU reference, no device

Writes <out-dir>/quickstart.json (the same JSON as POST /predict, minus the server's decode timing) and, when the
sample's .reference.json is present, prints the agreement of the mask with its fp32 CPU reference mask. The default
input is the shipped sample code/tt_medsam/samples/spleen_10_z026.png with the box of its .reference.json (the same box
as the README when that file is absent), found relative to this file.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SAMPLE = REPO / "code" / "tt_medsam" / "samples" / "spleen_10_z026.reference.json"
ap = argparse.ArgumentParser()
ap.add_argument("--reference", default=str(SAMPLE), help="a samples/*.reference.json (image and box)")
ap.add_argument("--backend", choices=["tt", "cpu_fp32"], default=None)
ap.add_argument("--profile", choices=["fast", "accurate"], default=None)
ap.add_argument("--device-id", type=int, default=0)
ap.add_argument("--weights-dir", default=None, help="a directory holding medsam_vit_b.pth (default: HF snapshot)")
ap.add_argument("--no-warmup", action="store_true", help="skip the warm-up call (ttsim: it costs a full forward)")
ap.add_argument("--tag", default="", help="free-form marker on the command line, to find this process (not used)")
ap.add_argument("--out-dir", default=str(REPO / "examples" / "output"))
args = ap.parse_args()
# Without the reference file (this release ships none) the sample image runs with the README's box, unscored.
ref_path = Path(args.reference)
ref = json.loads(ref_path.read_text()) if ref_path.is_file() or args.reference != str(SAMPLE) else \
    {"input": "spleen_10_z026.png", "box_xyxy": [77.0, 186.0, 140.5, 292.5]}
image, box = ref_path.parent / ref["input"], ref["box_xyxy"]

# --- the model card snippet --------------------------------------------------------------------------------------
from tt_medsam import MedSAM

with MedSAM.from_pretrained(backend=args.backend, profile=args.profile, device_id=args.device_id,
                            weights_dir=args.weights_dir, warmup=False if args.no_warmup else None) as model:
    out = model(image, [box])     # image: path, PIL image or array; boxes: [[x0, y0, x1, y1], ...] in image pixels
    info = model.info

m = out.to_dict()["masks"][0]
print(m["area_px"], round(m["iou_pred"], 4), m["box_xyxy"])
# ------------------------------------------------------------------------------------------------------------------


from tt_medsam.api import rle_decode  # noqa: E402

agreement = {}
if "reference" in ref:
    want = rle_decode(ref["reference"]["mask_rle"]).astype(bool)
    got = out.masks[0].astype(bool)
    inter, total = int((want & got).sum()), int(want.sum() + got.sum())
    agreement = {"mask_dice_vs_fp32": 2 * inter / total if total else 1.0, "pixels_flipped": int((want != got).sum()),
                 "mask_sha256_equal": m["mask_sha256"] == ref["reference"]["mask_sha256"],
                 "iou_pred_abs_delta": abs(m["iou_pred"] - ref["reference"]["iou_pred"])}
out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
result = {"input": ref["input"], "backend": info["backend"], "profile": info["profile"], "precision": info["precision"],
          "device": info["device"], "weights": info["weights"], "warmup_ms": info["warmup_ms"], "boot_ms": info["boot_ms"],
          "vs_fp32_reference": agreement, "output": out.to_dict()}
(out_dir / "quickstart.json").write_text(json.dumps(result, indent=1) + "\n")
print(json.dumps({"backend": info["backend"], "profile": info["profile"], **agreement, "timing_ms": out.timing_ms}))
print(f"wrote {out_dir / 'quickstart.json'}")
sys.exit(0)
