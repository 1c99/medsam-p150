"""End-to-end device forward on one golden sample: image -> encoder -> decoder -> mask, chained (no golden re-feeding).

Records chained PCC / NRMSE at every stage, sim wall time per stage, final-mask Dice vs the fp32 mask,
DSC vs ground truth for both, and checks the e2e gates in tests/test_pcc_device.gates.json.

  code/scripts/sim.sh code/scripts/run_e2e.py --profile fast --sample spleen_10_z026
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import ttnn

from tt_medsam.host.metrics import dice, nsd
from tt_medsam.host.postprocess import logits_to_mask
from tt_medsam.reference.model import MedSAMReference
from tt_medsam.tt.common import open_device
from tt_medsam.tt.model import TtMedSAM
from tt_medsam.tt.profiles import PROFILES
from tt_medsam.tt.stages import GOLDENS, agreement, load_golden, to_golden_layout

REPO = Path(__file__).resolve().parents[2]
GATES = REPO / "code" / "tt_medsam" / "tests" / "test_pcc_device.gates.json"


def provenance() -> dict:
    def git(*a):
        return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout.strip()

    return {"git_head": git("rev-parse", "HEAD"), "code_dirty": bool(git("status", "--porcelain", "code"))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", choices=sorted(PROFILES), required=True)
    ap.add_argument("--sample", default="spleen_10_z026")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    out = args.out or REPO / "eval" / "sim" / f"e2e_{args.profile}_{args.sample}.json"
    meta = json.loads((GOLDENS / "manifest.json").read_text())["samples"][args.sample]

    prov = provenance()
    stages, last = {}, [time.perf_counter()]

    def on_stage(name, t):
        now = time.perf_counter()
        want = load_golden(args.sample, name)
        a = agreement(to_golden_layout(name, ttnn.to_torch(t), tuple(want.shape)), want)
        stages[name] = a.as_dict() | {"sim_wall_s_since_previous": round(now - last[0], 1)}
        print(f"{name:28s} pcc={a.pcc:.6f} nrmse={a.nrmse:.5f} max_abs={a.max_abs:.4g} (+{now - last[0]:.1f}s sim)", flush=True)
        last[0] = time.perf_counter()

    device = open_device()
    try:
        model = TtMedSAM(MedSAMReference(precision="fp32"), device, PROFILES[args.profile])
        t0 = time.perf_counter()
        last[0] = t0
        embedding = model.encode(load_golden(args.sample, "input.image"), on_stage)
        t1 = time.perf_counter()
        logits, iou = model.decode(embedding, load_golden(args.sample, "input.boxes"), on_stage)
        t2 = time.perf_counter()
    finally:
        ttnn.close_device(device)

    h, w = meta["height"], meta["width"]
    gt = load_golden(args.sample, "input.gt").numpy() > 0
    ref_mask = load_golden(args.sample, "output.mask").numpy()
    tt_mask = logits_to_mask(logits.numpy(), h, w)[0]
    spacing = tuple(meta["spacing_yx_mm"])
    task = {
        "mask_dice_tt_vs_fp32": dice(ref_mask > 0, tt_mask > 0),
        "pixels_flipped": int((ref_mask != tt_mask).sum()),
        "dsc_gt_tt": dice(gt, tt_mask), "dsc_gt_fp32": dice(gt, ref_mask), "dsc_gt_fp32_manifest": meta["dsc"],
        "nsd_gt_tt": nsd(gt, tt_mask, spacing), "nsd_gt_fp32_manifest": meta["nsd"],
        "iou_tt": float(iou[0, 0]), "iou_fp32": float(load_golden(args.sample, "decoder.iou_head")[0, 0]),
    }
    gates = json.loads(GATES.read_text())["e2e"][args.profile]
    checks = {k: (stages[k]["pcc"] >= g["pcc_min"] and stages[k]["nrmse"] <= g["nrmse_max"]) for k, g in gates["stages"].items()}
    checks["mask_dice_tt_vs_fp32"] = task["mask_dice_tt_vs_fp32"] >= gates["mask_dice_min"]
    report = {"profile": args.profile, "sample": args.sample, "provenance": prov, "stages": stages, "task": task,
              "sim_wall_s": {"encoder": round(t1 - t0, 1), "decoder_per_box": round(t2 - t1, 1)},
              "note": "sim wall times are ttsim on the Lima VM, not p150 latency", "gates": gates, "pass": checks}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"task": task, "sim_wall_s": report["sim_wall_s"], "pass": checks}, indent=1))
    print(f"wrote {out}")
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
