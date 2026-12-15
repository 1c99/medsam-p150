"""Check the bf16 emulation against native torch bf16 on the samples both eval runs saved logits for.
Writes eval/bf16_emulation_check.json."""

import json
from pathlib import Path

import numpy as np

from tt_medsam.data import msd_spleen
from tt_medsam.host.metrics import dice, pcc
from tt_medsam.host.postprocess import logits_to_mask

RUNS = msd_spleen.DEFAULT_ROOT.parent / "runs"  # MEDSAM_DATA, as eval.py
REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    ids = sorted(p.stem for p in (RUNS / "cpu_bf16native").glob("*.npy") if (RUNS / "cpu_bf16" / p.name).exists())
    rows = []
    for i in ids:
        fp32, emu, nat = (np.load(RUNS / b / f"{i}.npy") for b in ("cpu_fp32", "cpu_bf16", "cpu_bf16native"))
        m = {k: logits_to_mask(v, 512, 512)[0] for k, v in (("fp32", fp32), ("emu", emu), ("nat", nat))}
        rows.append({"id": i, "pcc_emu_native": pcc(emu, nat), "pcc_emu_fp32": pcc(emu, fp32), "pcc_native_fp32": pcc(nat, fp32),
                     "maxabs_emu_native": float(np.abs(emu - nat).max()), "maxabs_native_fp32": float(np.abs(nat - fp32).max()),
                     "mask_dsc_emu_native": dice(m["emu"], m["nat"]), "mask_dsc_native_fp32": dice(m["nat"], m["fp32"])})
    out = {"n": len(rows), "note": "masks compared at 512x512 (all Spleen slices are 512x512)", "samples": rows,
           "min": {k: min(r[k] for r in rows) for k in rows[0] if k.startswith(("pcc", "mask"))}}
    (REPO / "eval" / "bf16_emulation_check.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["min"], indent=1))


if __name__ == "__main__":
    main()
