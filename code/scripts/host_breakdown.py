#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage-by-stage wall time of one warm ``model(image, [box])`` on the tt backend, with a device sync after every
device stage so each stage owns its device time. Appends one JSON line to --out.

    python code/scripts/host_breakdown.py --profile fast --iters 10 --out packaging/evidence/speed/p150_fast_breakdown.jsonl

The stages are the ones MedSAM.prepare / run / Segmentation.to_dict do, called one at a time:
decode (PNG bytes -> array), resize (image_to_input minus its min-max), minmax, host_tensor (NCHW fp32 -> host
bfloat16 ROW_MAJOR in the encoder's upload layout, tt.trace.host_image), upload, encoder, prompt (host prompt encoder + token upload), decoder, readback (logits, and
the IoU token through the host IoU head),
postprocess (sigmoid, bilinear to the input size, threshold), json (to_dict + json.dumps). ``api_call`` is the
unsplit ``model(image, [box])`` on the same image.
``program_cache_entries`` before and after the timed calls shows whether a call compiles anything.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SAMPLE = REPO / "code" / "tt_medsam" / "samples" / "spleen_10_z026.png"
sys.path.insert(0, str(REPO / "code" / "scripts"))

from speed_table import CODE_DIRTY, CODE_HEAD, stats  # noqa: E402


def breakdown(model, png: bytes, box, iters: int) -> dict:
    import torch
    import ttnn

    from tt_medsam.api import load_image
    from tt_medsam.host.postprocess import logits_to_mask
    from tt_medsam.host.preprocess import box_to_1024, image_to_input
    from tt_medsam.tt.model import LOW_RES
    from tt_medsam.tt.trace import host_image

    tt = model._backend.model
    dev = tt.device
    sync = lambda: ttnn.synchronize_device(dev)  # noqa: E731
    stages: dict[str, list[float]] = {}

    def lap(name, t0):
        now = time.perf_counter()
        stages.setdefault(name, []).append((now - t0) * 1e3)
        return now

    for _ in range(iters):
        t = time.perf_counter()
        arr = load_image(png)
        t = lap("decode", t)
        x = image_to_input(arr)
        t = lap("resize_and_minmax", t)
        b1024 = torch.from_numpy(box_to_1024(np.asarray(box, np.float32), *arr.shape[:2]))
        host = host_image(torch.from_numpy(x))
        t = lap("host_tensor", t)
        dev_img = ttnn.to_device(host, dev)
        sync()
        t = lap("upload", t)
        emb = tt.encoder.forward(dev_img)
        sync()
        t = lap("encoder", t)
        src = ttnn.add(emb, tt.dense)
        tokens = tt.decoder.upload_tokens(tt.sparse_prompt(b1024))
        sync()
        t = lap("prompt", t)
        lo, iou_token = tt.decoder(src, tt.image_pe, tokens)
        sync()
        t = lap("decoder", t)
        logits = ttnn.to_torch(lo).float().reshape(1, 1, LOW_RES, LOW_RES).numpy()
        tt.decoder.iou(iou_token)
        t = lap("readback", t)
        logits_to_mask(logits, *arr.shape[:2])
        t = lap("postprocess", t)
        seg = model(arr, [box])
        t = time.perf_counter()
        json.dumps(seg.to_dict())
        lap("json", t)

    raw = load_image(png)
    resized = image_to_input(raw)
    for _ in range(iters):
        t = time.perf_counter()
        (resized - resized.min()) / np.clip(resized.max() - resized.min(), 1e-8, None)
        lap("minmax", t)
        t = time.perf_counter()
        model(png, [box])
        lap("api_call", t)
    out = {k: stats(v) for k, v in stages.items()}
    out["resize"] = {"p50": round(out["resize_and_minmax"]["p50"] - out["minmax"]["p50"], 3), "derived": True}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="fast")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from tt_medsam import MedSAM

    sample = json.loads(SAMPLE.with_suffix("").with_suffix(".reference.json").read_text())
    box = sample["box_xyxy"]
    png = SAMPLE.read_bytes()
    with MedSAM.from_pretrained(backend="tt", profile=args.profile, warmup=True) as model:
        model(png, [box])
        dev = model._backend.model.device
        before = dev.num_program_cache_entries()
        ms = breakdown(model, png, box, args.iters)
        after = dev.num_program_cache_entries()
        rec = {"row": "host_breakdown", "profile": args.profile, "ms": ms, "iters": args.iters,
               "device": model.device_info,
               "program_cache_entries": {"before": before, "after": after},
               "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "git_head": CODE_HEAD, "code_dirty": CODE_DIRTY,
               "argv": sys.argv}
    with open(args.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    order = ("decode", "resize", "minmax", "host_tensor", "upload", "encoder", "prompt", "decoder", "readback",
             "postprocess", "json", "api_call")
    for k in order:
        print(f"{k:12s} {ms[k]['p50']:9.3f} ms")
    print("program cache entries", before, "->", after)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
