#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Smoke test of a running medsam-p150 server. Standard library only. Prints one PASS / FAIL line, exits 0 / 1.

    python smoke_test.py --url http://127.0.0.1:20000 --expect-backend cpu_fp32 --profile fast
    python smoke_test.py --url http://127.0.0.1:20000 --manifest tt-model.yaml --expect-backend tt
    python smoke_test.py --url http://127.0.0.1:20000 --expect-backend tt --boxes 3 --check-limits

Checks: /health ok within --wait s; /info and /v1/models answer; /info backend and profile; POST /predict of the
shipped sample returns the documented keys and agrees with <sample>.reference.json within REFERENCE_GATES; a
malformed image returns 400. --boxes N sends the reference box plus N - 1 boxes grown by 16 px each in the same
/predict (one encoder run, grown boxes clipped to the image), expects a distinct mask for each distinct box, and gates box 0 (mask Dice
and iou_pred). --check-limits sends --max-boxes + 1 boxes, an image of
more than --max-pixels pixels, and a request declaring a body far over MEDSAM_MAX_BODY_MB; they must get 400, 400, 413.
"""
import argparse
import base64
import http.client
import json
import math
import re
import struct
import sys
import time
import urllib.parse
import zlib
import urllib.error
import urllib.request
from pathlib import Path

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
DEFAULT_SAMPLE = SAMPLES / "spleen_10_z026.reference.json"
# Same threshold as the e2e gate sample.mask_dice_vs_fp32 (tests/test_e2e_device.gates.json). The cpu_fp32
# backend is the reference itself, so it must reproduce the mask bit for bit and the IoU to float tolerance.
REFERENCE_GATES = {"mask_dice_vs_fp32_min": 0.99, "iou_pred_abs_err_vs_fp32_max": 0.02}
CPU_IOU_ATOL = 1e-4
MASK_KEYS = {"box_xyxy", "iou_pred", "area_px", "mask_sha256", "mask_rle"}


def call(url, path, body=None, timeout=60.0):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url.rstrip("/") + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except ValueError:
            return e.code, {}


def rle_ones(rle):
    """Indices (row-major) of the 1-pixels of an RLE mask, as a set."""
    ones, pos = set(), 0
    for i, c in enumerate(rle["counts"]):
        if i % 2:
            ones.update(range(pos, pos + c))
        pos += c
    return ones


def png_gray(side: int) -> bytes:
    """A black 8-bit grayscale PNG of side x side pixels (a few kB for any side)."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    raw = zlib.compress(bytes(side + 1) * side, 9)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", raw) + chunk(b"IEND", b""))


def declared_oversize_body(url, declared=1 << 40):
    """POST /predict declaring a Content-Length of `declared` bytes and sending none of it: the status code."""
    u = urllib.parse.urlsplit(url)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=60)
    try:
        conn.putrequest("POST", "/predict")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", str(declared))
        conn.endheaders()
        return conn.getresponse().status
    finally:
        conn.close()


def check_limits(a, image_b64, box):
    """Status codes of the three over-limit requests, and the names of those that were not refused as expected."""
    s_boxes, r_boxes = call(a.url, "/predict", {"image": image_b64, "boxes": [box] * (a.max_boxes + 1)})
    big = base64.b64encode(png_gray(math.isqrt(a.max_pixels) + 1)).decode()
    s_pixels, r_pixels = call(a.url, "/predict", {"image": big, "boxes": [[0, 0, 8, 8]]})
    limits = {"too_many_boxes": s_boxes, "too_many_pixels": s_pixels, "body_over_limit": declared_oversize_body(a.url)}
    wrong = [k for k, (want, named, r) in {"too_many_boxes": (400, "MEDSAM_MAX_BOXES", r_boxes),
                                           "too_many_pixels": (400, "MEDSAM_MAX_PIXELS", r_pixels),
                                           "body_over_limit": (413, None, {})}.items()
             if limits[k] != want or (named and named not in str(r.get("detail")))]
    return limits, wrong


def default_profile(manifest):
    """default_profile of tt-model.yaml, or of a staged package's tt_kernel_manifest.json (container block)."""
    text = Path(manifest).read_text()
    if manifest.endswith(".json"):
        c = json.loads(text).get("container") or {}
        profiles = c.get("serve_profiles") or [{}]
        return c.get("default_profile") or profiles[0].get("name")
    m = re.search(r"^default_profile:\s*\"?(\w+)", text, re.M)
    return m.group(1) if m else None


def run(a):
    deadline = time.time() + a.wait
    while True:
        try:
            status, h = call(a.url, "/health", timeout=10)
            if status == 200 and h.get("status") == "ok":
                break
            if h.get("status") == "error":
                return False, f"/health error: {h.get('error')}", {}
        except OSError:
            pass
        if time.time() > deadline:
            return False, f"/health not ok within {a.wait} s", {}
        time.sleep(2)
    s_info, info = call(a.url, "/info")
    s_models, models = call(a.url, "/v1/models")
    if s_info != 200 or s_models != 200 or not models.get("data"):
        return False, f"/info {s_info}, /v1/models {s_models}", {}
    want_profile = a.profile or (default_profile(a.manifest) if a.manifest else None)
    if a.expect_backend and info.get("backend") != a.expect_backend:
        return False, f"/info backend {info.get('backend')} != {a.expect_backend}", {}
    if want_profile and info.get("profile") != want_profile:
        return False, f"/info profile {info.get('profile')} != {want_profile}", {}

    ref = json.loads(Path(a.sample).read_text())
    image = (Path(a.sample).parent / ref["input"]).read_bytes()
    x0, y0, x1, y1 = ref["box_xyxy"]
    boxes = [[max(0.0, x0 - g), max(0.0, y0 - g), min(float(ref["width"]), x1 + g), min(float(ref["height"]), y1 + g)]
             for g in (16.0 * k for k in range(a.boxes))]
    t0 = time.time()
    status, out = call(a.url, "/predict", {"image": base64.b64encode(image).decode(), "boxes": boxes}, timeout=a.timeout)
    wall = time.time() - t0
    if status != 200:
        return False, f"/predict HTTP {status}: {out}", {}
    missing = {"height", "width", "masks", "timing_ms"} - set(out) or (MASK_KEYS - set(out["masks"][0]) if out["masks"] else {"masks[0]"})
    if missing or not {"decode", "model_call", "total"} <= set(out["timing_ms"]):
        return False, f"/predict response missing {sorted(missing) or 'timing_ms keys'}", {}
    if len(out["masks"]) != len(boxes):
        return False, f"/predict returned {len(out['masks'])} masks for {len(boxes)} boxes", {}
    m, r = out["masks"][0], ref["reference"]
    got, want = rle_ones(m["mask_rle"]), rle_ones(r["mask_rle"])
    dice = 2 * len(got & want) / (len(got) + len(want)) if (got or want) else 1.0
    result = {"backend": info.get("backend"), "profile": info.get("profile"), "sample": ref["input"],
              "mask_dice_vs_fp32": dice, "pixels_flipped": len(got ^ want), "area_px": m["area_px"],
              "iou_pred": m["iou_pred"], "iou_pred_fp32": r["iou_pred"],
              "mask_sha256_equal": m["mask_sha256"] == r["mask_sha256"], "predict_wall_s": round(wall, 3),
              "timing_ms": out["timing_ms"], "precision": info.get("precision"), "device": info.get("device"),
              "weights": info.get("weights"),
              "boxes": [{"box_xyxy": b, "iou_pred": mk["iou_pred"], "area_px": mk["area_px"]} for b, mk in zip(boxes, out["masks"])]}
    if dice < REFERENCE_GATES["mask_dice_vs_fp32_min"]:
        return False, f"mask Dice vs fp32 {dice:.5f} < {REFERENCE_GATES['mask_dice_vs_fp32_min']}", result
    if not abs(m["iou_pred"] - r["iou_pred"]) <= REFERENCE_GATES["iou_pred_abs_err_vs_fp32_max"]:
        return False, (f"box 0 iou_pred {m['iou_pred']:.4f} vs fp32 {r['iou_pred']:.4f} differs by more than "
                       f"{REFERENCE_GATES['iou_pred_abs_err_vs_fp32_max']}"), result
    first_mask = {}
    for b, mk in zip(boxes, out["masks"]):
        first_mask.setdefault(tuple(b), mk["mask_sha256"])
    if len(set(first_mask.values())) != len(first_mask):
        return False, f"the {len(first_mask)} distinct boxes did not return {len(first_mask)} distinct masks", result
    if info.get("backend") == "cpu_fp32" and (not result["mask_sha256_equal"] or abs(m["iou_pred"] - r["iou_pred"]) > CPU_IOU_ATOL):
        return False, "cpu_fp32 output differs from the reference (mask sha256 or iou_pred)", result
    s_bad, _ = call(a.url, "/predict", {"image": "not base64!", "boxes": [ref["box_xyxy"]]})
    s_box, _ = call(a.url, "/predict", {"image": base64.b64encode(image).decode(), "boxes": [[10, 10, 5, 5]]})
    s_schema, _ = call(a.url, "/predict", {"image": "", "boxes": [], "unknown": 1})
    result["malformed_status"] = {"bad_base64": s_bad, "bad_box": s_box, "unknown_field": s_schema}
    if (s_bad, s_box, s_schema) != (400, 400, 422):
        return False, f"malformed requests returned {result['malformed_status']}, want 400/400/422", result
    if a.check_limits:
        result["limits"], wrong = check_limits(a, base64.b64encode(image).decode(), ref["box_xyxy"])
        if wrong:
            return False, f"over-limit requests not refused: {wrong} ({result['limits']}, want 400/400/413)", result
    return True, (f"backend={result['backend']} profile={result['profile']} mask_dice_vs_fp32={dice:.5f} "
                  f"pixels_flipped={result['pixels_flipped']} iou_pred={m['iou_pred']:.4f} boxes={len(boxes)}"
                  + (f" limits={result['limits']}" if a.check_limits else "")), result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:20000")
    ap.add_argument("--wait", type=float, default=600.0, help="seconds to wait for /health ok")
    ap.add_argument("--timeout", type=float, default=600.0, help="seconds for the /predict call")
    ap.add_argument("--expect-backend", choices=["tt", "cpu_fp32"])
    ap.add_argument("--profile", choices=["fast", "accurate"])
    ap.add_argument("--manifest", help="tt-model.yaml: expect its default_profile when --profile is not given")
    ap.add_argument("--sample", default=str(DEFAULT_SAMPLE))
    ap.add_argument("--out", help="write the result JSON here")
    ap.add_argument("--boxes", type=int, choices=[1, 2, 3], default=1, help="boxes in the /predict call (box 0 is gated)")
    ap.add_argument("--check-limits", action="store_true", help="also send over-limit requests (400, 400, 413 expected)")
    ap.add_argument("--max-boxes", type=int, default=16, help="the server's MEDSAM_MAX_BOXES")
    ap.add_argument("--max-pixels", type=int, default=3072 * 3072, help="the server's MEDSAM_MAX_PIXELS")
    a = ap.parse_args(argv)
    ok, msg, result = run(a)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"pass": ok, "message": msg, **result}, indent=1) + "\n")
    print(("PASS " if ok else "FAIL ") + msg)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
