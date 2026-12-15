"""Build the fixed, patient-disjoint GATE and HELD-OUT slice splits for MSD Task09_Spleen.

Cases are ordered by sha256(case_id); the first 20 are GATE, the other 21 HELD-OUT. From each
split's pool of slices with spleen left after upstream filtering, 100 are drawn with a fixed seed.
Writes eval/splits.json (committed). Rerunning on the same data reproduces it byte for byte.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tt_medsam.data.msd_spleen import DEFAULT_ROOT, case_ids, load_label
from tt_medsam.weights import sha256_file

SEED = 20261021
N_GATE_CASES = 20
N_PER_SPLIT = 100
OUT = Path(__file__).resolve().parents[2] / "eval" / "splits.json"


def main(root: Path, out: Path) -> None:
    ids = sorted(case_ids(root), key=lambda c: hashlib.sha256(c.encode()).hexdigest())
    assert len(ids) == 41, f"expected 41 labelled cases, found {len(ids)}"
    by_split = {"gate": sorted(ids[:N_GATE_CASES]), "heldout": sorted(ids[N_GATE_CASES:])}
    rng = np.random.default_rng(SEED)
    splits = {}
    for name, cases in by_split.items():
        pool = []
        for case in cases:
            label, _ = load_label(case, root)
            pool += [(case, int(z)) for z in np.flatnonzero(label.reshape(label.shape[0], -1).any(axis=1))]
        picked = sorted(pool[i] for i in rng.choice(len(pool), N_PER_SPLIT, replace=False))
        splits[name] = {
            "cases": cases,
            "pool_size": len(pool),
            "samples": [{"id": f"{c}_z{z:03d}", "case": c, "z": z} for c, z in picked],
        }
    assert not set(by_split["gate"]) & set(by_split["heldout"]), "splits share a patient"
    manifest = {
        "dataset": "MSD Task09_Spleen (CC-BY-SA 4.0), imagesTr/labelsTr",
        "source": "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task09_Spleen.tar",
        "seed": SEED,
        "label_sha256": {c: sha256_file(root / "labelsTr" / f"{c}.nii.gz") for c in sorted(ids)},
        "rule": "heldout is never used to choose device precision; report it once precision is frozen",
        **splits,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {out}: gate {len(by_split['gate'])} cases / pool {splits['gate']['pool_size']}, "
          f"heldout {len(by_split['heldout'])} cases / pool {splits['heldout']['pool_size']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    main(args.root, args.out)
