#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage breakdown of warm MedSAM calls through the Python API: preprocess, encoder, decoder (per box), postprocess and
end to end, p50 / p99 over --iters warm calls, on the shipped sample.

    python code/scripts/bench.py --host-only                  # host stages only, no model, no device
    python code/scripts/bench.py --profile fast --iters 20    # tt backend on a p150
    python code/scripts/bench.py --backend cpu_fp32 --iters 3 # the fp32 CPU reference
    python code/scripts/bench.py --profile fast --iters 1 --no-warmup   # ttsim: one call, labelled simulator time

Under ttsim (TT_METAL_SIMULATOR set) it prints "simulator: timings are not hardware latency" and labels the JSON so.
Writes --out (default: print only).
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

SAMPLE = Path(__file__).resolve().parents[1] / "tt_medsam" / "samples" / "spleen_10_z026.reference.json"


def stats(values):
    a = np.asarray(values, dtype=np.float64)
    return {"p50": round(float(np.percentile(a, 50)), 3), "p99": round(float(np.percentile(a, 99)), 3),
            "min": round(float(a.min()), 3), "n": int(a.size)}


def host_only(ref, image_path, iters):
    from tt_medsam.api import load_image
    from tt_medsam.host.postprocess import logits_to_mask
    from tt_medsam.host.preprocess import box_to_1024, image_to_input

    rng = np.random.default_rng(0)
    logits = rng.normal(size=(1, 1, 256, 256)).astype(np.float32)
    times = {"decode_image": [], "preprocess": [], "postprocess": []}
    for _ in range(iters + 1):
        t0 = time.perf_counter()
        arr = load_image(image_path)
        t1 = time.perf_counter()
        image_to_input(arr)
        box_to_1024(ref["box_xyxy"], ref["height"], ref["width"])
        t2 = time.perf_counter()
        logits_to_mask(logits, ref["height"], ref["width"])
        t3 = time.perf_counter()
        for k, a, b in (("decode_image", t0, t1), ("preprocess", t1, t2), ("postprocess", t2, t3)):
            times[k].append((b - a) * 1e3)
    return {k: stats(v[1:]) for k, v in times.items()}


def model_calls(ref, image_path, iters, backend, profile, boxes, warmup):
    from tt_medsam import MedSAM

    keys = ("preprocess", "encoder", "decoder", "decoder_per_box", "postprocess", "e2e")
    times = {k: [] for k in keys}
    with MedSAM.from_pretrained(backend=backend, profile=profile, warmup=warmup) as model:
        info = model.info
        for _ in range(iters):
            out = model(image_path, [ref["box_xyxy"]] * boxes)
            for k in keys:
                times[k].append(out.timing_ms[k])
    return {k: stats(v) for k, v in times.items()}, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host-only", action="store_true")
    ap.add_argument("--backend", choices=["tt", "cpu_fp32"], default="tt")
    ap.add_argument("--profile", choices=["fast", "accurate"], default=None)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--boxes", type=int, default=1, help="boxes per call (the decoder runs once per box)")
    ap.add_argument("--no-warmup", action="store_true", help="skip the warm-up call (ttsim: the first timed call then includes kernel compilation)")
    ap.add_argument("--tag", default="", help="free-form marker on the command line, to find this process (not used)")
    ap.add_argument("--out")
    a = ap.parse_args()
    ref = json.loads(SAMPLE.read_text())
    image_path = SAMPLE.parent / ref["input"]
    simulator = bool(os.environ.get("TT_METAL_SIMULATOR")) and not a.host_only and a.backend == "tt"
    if simulator:
        print("simulator: timings are not hardware latency", flush=True)
    report = {"sample": ref["input"], "iters": a.iters, "host": f"{platform.platform()} {platform.machine()}",
              "units": "ms", "simulator": simulator}
    if a.host_only:
        report["mode"] = "host-only"
        report["stages"] = host_only(ref, image_path, a.iters)
    else:
        report["mode"] = a.backend
        report["stages"], info = model_calls(ref, image_path, a.iters, a.backend, a.profile, a.boxes, not a.no_warmup)
        report.update(profile=info["profile"], precision=info["precision"], device=info["device"], boxes=a.boxes,
                      warmup=not a.no_warmup)
    if simulator:
        report["note"] = "simulator: timings are not hardware latency"
    print(json.dumps(report, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
