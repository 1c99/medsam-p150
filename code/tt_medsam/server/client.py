#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Minimal client for POST /predict. Standard library only (Python 3.9+), so it runs anywhere.

    python client.py slice.png --box 77 186 140.5 292.5 --url http://127.0.0.1:20000      # send, print a summary
    python client.py slice.png --box 77 186 140.5 292.5 --out req.json                     # write the request body
    curl -s -X POST http://127.0.0.1:20000/predict -H 'Content-Type: application/json' -d @req.json

The image is an 8-bit PNG or JPEG (CT already windowed). Boxes are x0 y0 x1 y1 in image pixels; repeat --box for
several boxes (the encoder runs once, the decoder once per box). --save-masks writes each mask as a PGM file.
"""
import argparse
import base64
import json
import os
import sys
import urllib.error
import urllib.request


def build_request(image_path, boxes):
    with open(image_path, "rb") as f:
        return {"image": base64.b64encode(f.read()).decode("ascii"), "boxes": [list(map(float, b)) for b in boxes]}


def post(url, body, timeout=600.0):
    req = urllib.request.Request(url.rstrip("/") + "/predict", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def rle_decode(rle):
    """{"size": [H, W], "counts": [...]} (row-major, starting with a 0-run) -> list of H rows of 0/1."""
    h, w = rle["size"]
    flat = bytearray()
    for i, c in enumerate(rle["counts"]):
        flat += bytes([i % 2]) * c
    return [flat[r * w:(r + 1) * w] for r in range(h)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--box", nargs=4, type=float, action="append", required=True, metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--url")
    ap.add_argument("--out", help="write the request JSON here instead of (or as well as) sending it")
    ap.add_argument("--save-masks", help="path prefix for mask_<i>.pgm files; a directory in it is created (out/ writes out/mask_0.pgm)")
    ap.add_argument("--timeout", type=float, default=600.0)
    a = ap.parse_args(argv)
    body = build_request(a.image, a.box)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(body, f)
        print(f"wrote {a.out}")
    if not a.url:
        return 0
    status, resp = post(a.url, body, a.timeout)
    if status != 200:
        print(f"HTTP {status}: {resp}", file=sys.stderr)
        return 1
    if a.save_masks:
        os.makedirs(os.path.dirname(a.save_masks) or ".", exist_ok=True)
    for i, m in enumerate(resp["masks"]):
        print(f"box {i} {m['box_xyxy']}: area {m['area_px']} px, iou_pred {m['iou_pred']:.4f}")
        if a.save_masks:
            rows = rle_decode(m["mask_rle"])
            with open(f"{a.save_masks}mask_{i}.pgm", "wb") as f:
                f.write(f"P5 {resp['width']} {resp['height']} 255\n".encode())
                for row in rows:
                    f.write(bytes(255 * v for v in row))
    print("timing_ms", resp.get("timing_ms"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
