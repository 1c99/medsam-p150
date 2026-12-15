"""DSC / NSD eval of MedSAM with GT-box prompts on the fixed MSD Spleen splits (eval/splits.json).

A backend is a function (image (1, 3, 1024, 1024) f32 in [0, 1], boxes (B, 4) f32 xyxy in 1024 space)
-> (low-res logits (B, 1, 256, 256) f32, iou_pred (B,) f32). Host pre/post-processing and metrics are shared, so a
device backend plugs in as one more BACKENDS entry. Non-reference backends are also compared
per sample against the cpu_fp32 logits saved by an earlier cpu_fp32 run.

  python code/scripts/eval.py --backend cpu_fp32 --split all
  python code/scripts/eval.py --backend cpu_bf16 --split gate
  python code/scripts/eval.py --backend tt_fast --split heldout --precision-frozen --ids spleen_13_z028,spleen_16_z043
"""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np
import torch

from tt_medsam.data.msd_spleen import DEFAULT_ROOT, load_case
from tt_medsam.host.metrics import NSD_TOLERANCE_MM, dice, nsd, pcc
from tt_medsam.host.postprocess import logits_to_mask
from tt_medsam.host.preprocess import BBOX_SHIFT, box_1024_from_mask, image_to_input

Backend = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
REPO = Path(__file__).resolve().parents[2]
SPLITS = REPO / "eval" / "splits.json"
RUNS = DEFAULT_ROOT.parent / "runs"
REFERENCE = "cpu_fp32"


def reference_backend(precision: str) -> Backend:
    from tt_medsam.reference.model import MedSAMReference

    model = MedSAMReference(precision=precision)

    def run(image: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        logits, iou = model.decode(model.encode(torch.from_numpy(image)), torch.from_numpy(boxes))
        return logits.float().numpy(), iou.float().numpy()[:, 0]

    run.checkpoint = model.checkpoint
    return run


def tt_backend(profile: str) -> Backend:
    """TTNN on a p150 or ttsim (run inside the VM: code/scripts/sim.sh code/scripts/eval.py --backend tt_fast ...)."""
    import atexit

    import ttnn

    from tt_medsam.reference.model import MedSAMReference
    from tt_medsam.tt.common import open_device
    from tt_medsam.tt.model import TtMedSAM
    from tt_medsam.tt.profiles import PROFILES

    ref = MedSAMReference(precision="fp32")
    device = open_device()
    atexit.register(ttnn.close_device, device)
    model = TtMedSAM(ref, device, PROFILES[profile])

    def run(image: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        logits, iou = model.decode(model.encode(torch.from_numpy(image)), torch.from_numpy(boxes))
        return logits.numpy(), iou.numpy()[:, 0]

    run.checkpoint = ref.checkpoint
    return run


BACKENDS: dict[str, Callable[[], Backend]] = {
    "cpu_fp32": partial(reference_backend, "fp32"),
    "cpu_bf16": partial(reference_backend, "bf16_emulated"),
    "cpu_bf16native": partial(reference_backend, "bf16"),
    "tt_fast": partial(tt_backend, "fast"),
    "tt_accurate": partial(tt_backend, "accurate"),
}


def results_path(backend: str) -> Path:
    device, _, precision = backend.partition("_")
    return REPO / "eval" / f"results_{precision or 'default'}_{device}.json"


def select_samples(samples: list[dict], ids: list[str] | None) -> list[dict]:
    """The split's samples whose id is in ids, in split order; every id must exist in the split."""
    if ids is None:
        return samples
    unknown = sorted(set(ids) - {s["id"] for s in samples})
    if unknown:
        raise ValueError(f"ids not in this split: {unknown}")
    return [s for s in samples if s["id"] in set(ids)]


def summarize(values: list[float]) -> dict:
    a = np.asarray(values, dtype=np.float64)
    return {"mean": float(a.mean()), "std": float(a.std()), "median": float(np.median(a)), "min": float(a.min())}


def evaluate_split(backend_name: str, backend: Backend, samples: list[dict]) -> dict:
    """Every non-reference row is paired with the cpu_fp32 logits of the same sample, so vs_fp32.n == n; a missing
    reference file stops the run before the backend is called."""
    if backend_name != REFERENCE:
        missing = [s["id"] for s in samples if not (RUNS / REFERENCE / f"{s['id']}.npy").exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} {REFERENCE} reference logits missing under {RUNS / REFERENCE} "
                                    f"(first: {missing[:5]}); run --backend {REFERENCE} on this split first")
    rows, times, pre_times = [], [], []
    out_dir = RUNS / backend_name
    out_dir.mkdir(parents=True, exist_ok=True)
    by_case: dict[str, list[dict]] = {}
    for s in samples:
        by_case.setdefault(s["case"], []).append(s)
    for case_id, case_samples in by_case.items():
        case = load_case(case_id)
        for s in case_samples:
            image_u8, gt = case.image_u8[s["z"]], case.label[s["z"]] > 0
            h, w = gt.shape
            t0 = time.perf_counter()
            image, box = image_to_input(image_u8), box_1024_from_mask(gt)[None]
            t1 = time.perf_counter()
            logits, iou = backend(image, box)
            times.append(time.perf_counter() - t1)
            pre_times.append(t1 - t0)
            np.save(out_dir / f"{s['id']}.npy", logits.astype(np.float32))
            (out_dir / f"{s['id']}.iou.json").write_text(json.dumps({"iou_pred": [float(v) for v in iou]}) + "\n")
            mask = logits_to_mask(logits, h, w)[0]
            row = {"id": s["id"], "dsc": dice(gt, mask), "nsd": nsd(gt, mask, case.spacing_yx_mm),
                   "iou_pred": float(iou[0]), "box_1024": box[0].tolist(), "spacing_yx_mm": list(case.spacing_yx_mm), "gt_px": int(gt.sum())}
            ref_path = RUNS / REFERENCE / f"{s['id']}.npy"
            if backend_name != REFERENCE:
                ref_logits = np.load(ref_path)
                ref_mask = logits_to_mask(ref_logits, h, w)[0]
                row["vs_fp32"] = {"logits_pcc": pcc(ref_logits, logits), "mask_dsc": dice(ref_mask, mask),
                                  "dsc_ref": dice(gt, ref_mask), "pixels_flipped": int((ref_mask != mask).sum())}
                ref_iou = RUNS / REFERENCE / f"{s['id']}.iou.json"
                if ref_iou.exists():
                    row["vs_fp32"]["iou_abs_err"] = abs(float(iou[0]) - json.loads(ref_iou.read_text())["iou_pred"][0])
            rows.append(row)
            print(f"{backend_name} {s['id']} dsc={row['dsc']:.4f} nsd={row['nsd']:.4f} {times[-1]:.2f}s", flush=True)
    result = {"n": len(rows), "dsc": summarize([r["dsc"] for r in rows]), "nsd": summarize([r["nsd"] for r in rows]),
              "backend_seconds": summarize(times), "host_preprocess_seconds": summarize(pre_times), "samples": rows}
    paired = [r["vs_fp32"] | {"dsc": r["dsc"]} for r in rows if "vs_fp32" in r]
    if paired:
        delta = [abs(p["dsc"] - p["dsc_ref"]) for p in paired]
        result["vs_fp32"] = {"n": len(paired), "abs_delta_dsc": summarize(delta) | {"max": float(max(delta))},
                             "mean_delta_dsc": float(np.mean([p["dsc"] - p["dsc_ref"] for p in paired])),
                             "logits_pcc": summarize([p["logits_pcc"] for p in paired]),
                             "mask_agreement_dsc": summarize([p["mask_dsc"] for p in paired])}
        iou_err = [p["iou_abs_err"] for p in paired if "iou_abs_err" in p]
        if iou_err:
            result["vs_fp32"]["iou_abs_err"] = {"n": len(iou_err)} | summarize(iou_err) | {"max": float(max(iou_err))}
    return result


def environment(backend: Backend) -> dict:
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "code"], capture_output=True, text=True).stdout)
    return {"git_head": head, "code_dirty": dirty, "torch": torch.__version__, "threads": torch.get_num_threads(),
            "platform": f"{platform.platform()} {platform.machine()}", "python": platform.python_version(),
            "checkpoint": str(getattr(backend, "checkpoint", "")),
            "splits_sha256": hashlib.sha256(SPLITS.read_bytes()).hexdigest(), "argv": sys.argv}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=sorted(BACKENDS), required=True)
    ap.add_argument("--split", choices=["gate", "heldout", "all"], default="gate")
    ap.add_argument("--limit", type=int, default=None, help="first N samples per split (smoke runs only)")
    ap.add_argument("--ids", type=lambda v: v.split(","), default=None,
                    help="comma-separated sample ids of the split to run (split order kept; applied before --limit)")
    ap.add_argument("--precision-frozen", action="store_true",
                    help="required to run a non-reference backend on heldout: precision must already be chosen on gate")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    names = ["gate", "heldout"] if args.split == "all" else [args.split]
    if "heldout" in names and args.backend != REFERENCE and not args.precision_frozen:
        ap.error("heldout is never used to choose precision; pass --precision-frozen once the gate run fixed it")
    torch.use_deterministic_algorithms(True)
    splits = json.loads(SPLITS.read_text())
    backend = BACKENDS[args.backend]()
    report = {"backend": args.backend, "metric": {"dsc": "Dice", "nsd": f"normalized surface Dice @ {NSD_TOLERANCE_MM} mm"},
              "prompt": f"GT box at 1024 px, each side expanded by {BBOX_SHIFT} px (infer_SAM_2D_npz.py)",
              "environment": environment(backend), "splits": {}}
    for name in names:
        samples = select_samples(splits[name]["samples"], args.ids)[: args.limit]
        report["splits"][name] = evaluate_split(args.backend, backend, samples)
        r = report["splits"][name]
        print(f"[{args.backend}/{name}] n={r['n']} DSC={r['dsc']['mean']:.4f} NSD={r['nsd']['mean']:.4f}", flush=True)
        if "vs_fp32" in r:
            v = r["vs_fp32"]
            print(f"[{args.backend}/{name}] vs fp32: mean|dDSC|={v['abs_delta_dsc']['mean']:.5f} max={v['abs_delta_dsc']['max']:.5f} "
                  f"min logits PCC={v['logits_pcc']['min']:.5f}", flush=True)
    out = args.out or results_path(args.backend)
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
