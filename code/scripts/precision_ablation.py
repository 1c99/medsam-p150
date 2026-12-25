"""Which encoder knob cost the v0.1.0 fast profile its accuracy: run one block (fed its fp32 golden input) under
single-knob variants between that setting and the accurate encoder Precision, and report PCC / NRMSE per variant.

  code/scripts/sim.sh code/scripts/precision_ablation.py --block 0 --variants bf16_hifi2,bfp8_hifi4
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import ttnn

from tt_medsam.reference.model import MedSAMReference
from tt_medsam.tt.common import open_device, to_device
from tt_medsam.tt.encoder import WINDOWED, GLOBAL, AttentionConstants, Block
from tt_medsam.tt.profiles import PROFILES, Precision
from tt_medsam.tt.stages import agreement, load_golden

# Pinned: the committed eval/sim/ablation_*.json decompose the v0.1.0 fast encoder, not the current one.
FAST = Precision(ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2, fp32_dest_acc=False, approx=True)
VARIANTS = {
    "fast": FAST,
    "accurate": PROFILES["accurate"].encoder,
    "bf16_hifi2": replace(FAST, weights=ttnn.bfloat16),
    "bfp8_hifi4": replace(FAST, fidelity=ttnn.MathFidelity.HiFi4),
    "fast_fp32acc": replace(FAST, fp32_dest_acc=True),
    "fast_exact": replace(FAST, approx=False),
}
REPO = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--block", type=int, default=0)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--sample", default="spleen_10_z026")
    args = ap.parse_args()
    prev = "encoder.block00.in" if args.block == 0 else f"encoder.block{args.block - 1:02d}"
    stage = f"encoder.block{args.block:02d}"
    x_host, want = load_golden(args.sample, prev), load_golden(args.sample, stage)
    out = REPO / "eval" / "sim" / f"ablation_{stage}.json"
    results = json.loads(out.read_text()) if out.exists() else {}
    ref = MedSAMReference(precision="fp32")
    device = open_device()
    try:
        consts = {g: AttentionConstants.build(g, device) for g in (WINDOWED, GLOBAL)}
        x = to_device(x_host.reshape(1, 4096, 768), device)
        for name in args.variants.split(","):
            prec = VARIANTS[name]
            blk = Block.from_torch(ref.sam.image_encoder.blocks[args.block], device, prec.weights)
            t = time.perf_counter()
            got = ttnn.to_torch(blk(x, consts, prec, device)).float().reshape(want.shape)
            a = agreement(got, want)
            results[name] = a.as_dict() | {"sim_wall_s": round(time.perf_counter() - t, 1), "precision": repr(prec)}
            print(f"{stage} {name:14s} pcc={a.pcc:.6f} nrmse={a.nrmse:.5f} ({results[name]['sim_wall_s']}s sim)", flush=True)
            out.write_text(json.dumps(results, indent=1) + "\n")
    finally:
        ttnn.close_device(device)


if __name__ == "__main__":
    main()
