"""Per-stage PCC of the bf16-emulated reference against the fp32 goldens, as an early signal for TTNN gates.

chained: the whole model runs in bf16 emulation, so error accumulates as it would on device.
isolated: each encoder block gets its fp32 golden input, which is how a per-block device PCC test is set up.
Writes eval/bf16_stage_pcc.json.
"""

import json
from pathlib import Path

import numpy as np
import torch

from tt_medsam.host.metrics import pcc
from tt_medsam.reference.bf16 import Bf16Rounding, round_bf16
from tt_medsam.reference.model import STAGES, MedSAMReference

REPO = Path(__file__).resolve().parents[2]
GOLDENS = REPO / "eval" / "goldens"


def main() -> None:
    manifest = json.loads((GOLDENS / "manifest.json").read_text())
    emu = MedSAMReference(precision="bf16_emulated")
    report = {"precision": "bf16_emulated vs fp32 goldens", "samples": {}}
    for sid, m in manifest["samples"].items():
        g = lambda name: np.load(GOLDENS / sid / f"{name}.npy")
        chained = emu.run_with_intermediates(torch.from_numpy(g("input.image")), torch.tensor([m["box_1024"]]))
        isolated = {}
        blocks = emu.sam.image_encoder.blocks
        for i, blk in enumerate(blocks):
            x = g("encoder.block00.in" if i == 0 else f"encoder.block{i - 1:02d}")
            with torch.inference_mode(), Bf16Rounding():
                y = blk(round_bf16(torch.from_numpy(x)))
            isolated[f"encoder.block{i:02d}"] = pcc(g(f"encoder.block{i:02d}"), y.numpy())
        with torch.inference_mode(), Bf16Rounding():
            isolated["encoder.neck"] = pcc(g("encoder.neck"), emu.sam.image_encoder.neck(
                round_bf16(torch.from_numpy(g("encoder.block11"))).permute(0, 3, 1, 2)).numpy())
            low_res, _ = emu.decode(round_bf16(torch.from_numpy(g("encoder.neck"))), torch.tensor([m["box_1024"]]))
        isolated["decoder.low_res_logits (from fp32 embedding)"] = pcc(g("decoder.low_res_logits"), low_res.numpy())
        report["samples"][sid] = {
            "chained": {s.name: pcc(g(s.name), chained[s.name].numpy()) for s in STAGES},
            "isolated": isolated,
        }
        print(sid, {k: round(v, 5) for k, v in report["samples"][sid]["chained"].items() if "block" not in k or k.endswith("11")})
    stages = list(next(iter(report["samples"].values()))["chained"])
    report["min_over_samples"] = {
        "chained": {s: min(r["chained"][s] for r in report["samples"].values()) for s in stages},
        "isolated": {s: min(r["isolated"][s] for r in report["samples"].values()) for s in isolated},
    }
    (REPO / "eval" / "bf16_stage_pcc.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["min_over_samples"], indent=1))


if __name__ == "__main__":
    main()
