#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The card's speed table: four rows, each measured by one --part and appended as a JSON line to --out.

    python code/scripts/speed_table.py --part device --profile fast --out speed.jsonl            # traced encoder + decoder
    python code/scripts/speed_table.py --part python --profile fast --out speed.jsonl            # warm model(image, [box])
    python code/scripts/speed_table.py --part served --url http://127.0.0.1:20000 --out speed.jsonl
    python code/scripts/speed_table.py --render speed.jsonl --profile fast                       # markdown table
    python code/scripts/speed_table.py --part device --decoder-only --iters 2 --out sim.jsonl    # ttsim: decoder only

--part device opens the chip with a trace region, captures the encoder and one decoder pass as traces (tt/trace.py),
uploads each trace's input once outside the timed region, times trace replay to synchronize, and checks each traced
output bitwise against an untraced run of the same input.
If capture is refused (ttsim runs slow dispatch, which has no trace) it records the refusal and times the untraced
run instead; --render shows that as simulator wall clock on ttsim and as no number on a p150. --decoder-only uploads the fp32 golden embedding (eval/goldens) so ttsim skips the encoder, which takes
about 1 to 2 h of simulator time.

Rows from ttsim are simulator wall clock and render as "not a speed"; rows with no record render as
"runs on p150; not yet run". There is no GPU row.
"""
import argparse
import base64
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SAMPLE = REPO / "code" / "tt_medsam" / "samples" / "spleen_10_z026.reference.json"
GOLDENS = REPO / "eval" / "goldens"
WHERE = ("p150", "ttsim")
NOT_RUN = "runs on p150; not yet run"


@dataclass(frozen=True)
class Row:
    label: str
    part: str


ROWS = {
    "encoder_device": Row("Image encoder, device time (one 1024 x 1024 image, trace replay)", "device"),
    "decoder_device_per_box": Row("Mask decoder, device time per box (trace replay)", "device"),
    "python_call": Row("Python `model(image, [box])`, warm, one box (host pre/post + device)", "python"),
    "served_predict": Row("Served `POST /predict`, warm, one box (client wall time)", "served"),
}


def stats(values) -> dict:
    a = np.asarray(values, dtype=np.float64)
    return {"p50": round(float(np.percentile(a, 50)), 3), "min": round(float(a.min()), 3),
            "max": round(float(a.max()), 3), "n": int(a.size)}


def git_head() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def code_dirty() -> bool | None:
    try:
        return bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no", "code"], capture_output=True,
                                   text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        return None


CODE_HEAD, CODE_DIRTY = git_head(), code_dirty()  # at start: the code this process imported, even if HEAD moves later


def where_now() -> str:
    return "ttsim" if os.environ.get("TT_METAL_SIMULATOR") else "p150"


def make_record(row: str, *, where: str, profile: str, values_ms, traced: bool, **extra) -> dict:
    if row not in ROWS:
        raise ValueError(f"row {row!r} is not one of {sorted(ROWS)}")
    if where not in WHERE:
        raise ValueError(f"where {where!r} is not one of {WHERE}")
    return {"row": row, "where": where, "profile": profile, "traced": traced, "ms": stats(values_ms),
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "git_head": CODE_HEAD,
            "code_dirty": CODE_DIRTY, **extra}


def failed_checks(rec: dict) -> list[str]:
    """Outputs whose trace replay was not bit-identical to the untraced run."""
    checks = rec.get("bitwise_vs_untraced") or {}
    checks = {"out": checks} if "equal" in checks else checks
    return [k for k, v in checks.items() if not v["equal"]]


def cell(rec: dict | None) -> str:
    if rec is None:
        return NOT_RUN
    if failed_checks(rec):
        return f"no number: trace replay differs from the untraced run ({', '.join(failed_checks(rec))}). {NOT_RUN}"
    m = rec["ms"]
    how = ("trace replay" if ROWS[rec["row"]].part == "device" else "traced") if rec["traced"] else "untraced"
    if rec["where"] == "ttsim":
        why = f"; trace refused: {rec['trace_error']}" if rec.get("trace_error") else ""
        return (f"not a speed: {m['p50'] / 1e3:.1f} s ttsim wall clock, {how}, n={m['n']}{why}. {NOT_RUN}")
    if ROWS[rec["row"]].part == "device" and not rec["traced"]:
        return f"no number: trace capture failed ({rec.get('trace_error', 'unknown')}), so device time was not measured"
    return f"{m['p50']:.1f} ms (min {m['min']:.1f} / max {m['max']:.1f}, n={m['n']}, {how}, p150)"


def render(records: list[dict], profile: str) -> str:
    latest = {}
    for r in records:
        if r["profile"] == profile:
            latest[r["row"]] = r
    lines = [f"| {profile} profile | value |", "|---|---|"]
    lines += [f"| {row.label} | {cell(latest.get(key))} |" for key, row in ROWS.items()]
    return "\n".join(lines) + "\n"


def bitwise(a, b) -> dict:
    """Bit-for-bit equality of two torch tensors (dtype and shape must match too)."""
    import torch

    n = a.numel()
    if a.dtype != b.dtype or a.shape != b.shape:
        return {"equal": False, "n_diff": n, "n": n, "max_abs": float("inf")}
    ints = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    diff = a.contiguous().view(ints) != b.contiguous().view(ints)
    n_diff = int(diff.sum())
    max_abs = float((a.double() - b.double()).abs().max()) if n_diff else 0.0
    return {"equal": n_diff == 0, "n_diff": n_diff, "n": n, "max_abs": max_abs}


def trace_error(message: str) -> str:
    """The line of a TT_THROW message that says why (its other lines are a backtrace)."""
    lines = [ln.strip() for ln in message.splitlines() if ln.strip()]
    why = [ln for ln in lines if "not supported" in ln.lower()] or lines or ["unknown error"]
    return why[0][:200]


def sample() -> tuple[dict, Path]:
    ref = json.loads(SAMPLE.read_text())
    return ref, SAMPLE.parent / ref["input"]


def server_info(url: str, profile: str) -> dict:
    """The server's GET /info, checked to be the tt backend at ``profile``. The server, not this client, says where
    it runs (its ``simulator`` flag)."""
    with urllib.request.urlopen(url.rstrip("/") + "/info", timeout=60) as r:
        info = json.loads(r.read())
    if info.get("backend") != "tt":
        raise RuntimeError(f"the server runs backend {info.get('backend')!r}, not tt")
    if info.get("profile") != profile:
        raise RuntimeError(f"the server runs profile {info.get('profile')!r}, not {profile!r}")
    return info


def served_part(url: str, *, profile: str, iters: int, timeout: float = 7200.0) -> dict:
    """One warm-up request, then ``iters`` timed requests of the shipped sample and its box."""
    info = server_info(url, profile)
    where = "ttsim" if info.get("simulator") else "p150"
    ref, image_path = sample()
    body = json.dumps({"image": base64.b64encode(image_path.read_bytes()).decode("ascii"),
                       "boxes": [list(map(float, ref["box_xyxy"]))]}).encode()
    wall, server = [], {}
    for i in range(iters + 1):
        req = urllib.request.Request(url.rstrip("/") + "/predict", data=body, headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                out = json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"POST /predict: HTTP {e.code}") from e
        t1 = time.perf_counter()
        if i == 0:
            continue
        wall.append((t1 - t0) * 1e3)
        for k, v in (out.get("timing_ms") or {}).items():
            server.setdefault(k, []).append(v)
    return make_record("served_predict", where=where, profile=profile, values_ms=wall,
                       traced=bool((info.get("device") or {}).get("traced")), url=url,
                       server_info={k: info.get(k) for k in ("hardware", "device", "simulator", "precision")},
                       server_timing_ms={k: stats(v) for k, v in server.items()})


def python_part(*, profile: str, iters: int, where: str) -> dict:
    """``iters`` warm calls of the shipped MedSAM API (untraced, as served), wall time around the call."""
    from tt_medsam import MedSAM

    ref, image_path = sample()
    wall, e2e = [], []
    with MedSAM.from_pretrained(backend="tt", profile=profile, warmup=True) as model:
        for _ in range(iters):
            t0 = time.perf_counter()
            out = model(image_path, [ref["box_xyxy"]])
            wall.append((time.perf_counter() - t0) * 1e3)
            e2e.append(out.timing_ms["e2e"])
        info = model.info
    return make_record("python_call", where=where, profile=profile, values_ms=wall, traced=bool(info["device"].get("traced")),
                       api_timing_e2e_ms=stats(e2e), device=info["device"])


def timed(fn, sync, iters: int, clock=time.perf_counter) -> list[float]:
    out = []
    for _ in range(iters):
        t0 = clock()
        fn()
        sync()
        out.append((clock() - t0) * 1e3)
    return out


def time_replay(traced, host_inputs: tuple, sync, iters: int, clock=time.perf_counter) -> list[float]:
    """Device time: the inputs are uploaded and the queue drained before the clock starts; each sample is replay up
    to sync."""
    traced.load(*host_inputs)
    sync()
    return timed(traced.replay, sync, iters, clock)


def device_part(*, profile: str, iters: int, where: str, decoder_only: bool) -> list[dict]:
    """Untraced reference outputs and times first, then trace capture, replay times and the bitwise check."""
    import torch
    import ttnn

    from tt_medsam.api import MedSAM, load_image, resolve_weights
    from tt_medsam.host.preprocess import box_to_1024, image_to_input
    from tt_medsam.reference.model import MedSAMReference
    from tt_medsam.tt.common import open_device
    from tt_medsam.tt.model import TtMedSAM
    from tt_medsam.tt.profiles import PROFILES
    from tt_medsam.weights import ENV_CHECKPOINT, resolve
    from tt_medsam.tt.trace import (TRACE_REGION_SIZE, TraceUnavailable, host_image, host_tokens, trace_decoder,
                                    trace_encoder)

    ref, image_path = sample()
    image = torch.from_numpy(image_to_input(load_image(image_path)))  # encode() and host_image() take torch
    box = torch.as_tensor(box_to_1024(ref["box_xyxy"], ref["height"], ref["width"]), dtype=torch.float32).reshape(4)
    device = open_device(0, trace_region_size=TRACE_REGION_SIZE)
    sync = lambda: ttnn.synchronize_device(device)  # noqa: E731
    records, base = [], {"where": where, "profile": profile}
    try:
        weights = (resolve() if os.environ.get(ENV_CHECKPOINT)  # the ttsim scripts set MEDSAM_CKPT
                   else resolve_weights(MedSAM.DEFAULT_REPO, MedSAM.DEFAULT_REVISION, None))
        model = TtMedSAM(MedSAMReference(weights, precision="fp32"), device, PROFILES[profile])
        if decoder_only:
            golden = torch.from_numpy(np.load(GOLDENS / ref["input"].split(".")[0] / "encoder.neck.npy"))
            embedding = model.upload_embedding(golden)
        else:
            embedding = model.encode(image)
            sync()
            enc_untraced = timed(lambda: model.encode(image), sync, iters)
            enc_ref = ttnn.to_torch(model.encode(image))

        def decode_once():
            return model.decoder(ttnn.add(embedding, model.dense), model.image_pe,
                                 model.decoder.upload_tokens(model.sparse_prompt(box)))

        decode_once()
        sync()
        dec_untraced = timed(decode_once, sync, iters)
        dec_ref = [ttnn.to_torch(t) for t in decode_once()]
        try:
            if not decoder_only:
                enc_tr = trace_encoder(model)
                embedding = enc_tr.outputs[0]
                enc_in = host_image(image)
                enc_traced = time_replay(enc_tr, (enc_in,), sync, iters)
                enc_check = bitwise(enc_ref, ttnn.to_torch(enc_tr(enc_in)[0]))
            dec_tr = trace_decoder(model, embedding)
            tok = host_tokens(model, box)
            if not decoder_only:
                enc_tr(enc_in)
            dec_traced = time_replay(dec_tr, (tok,), sync, iters)
            outs = dec_tr(tok)
            dec_check = {name: bitwise(r, ttnn.to_torch(o)) for name, r, o in zip(("logits", "iou"), dec_ref, outs)}
        except TraceUnavailable as e:
            err = trace_error(str(e))
            print(f"trace unavailable: {err}", flush=True)
            if not decoder_only:
                records.append(make_record("encoder_device", values_ms=enc_untraced, traced=False, trace_error=err, **base))
            records.append(make_record("decoder_device_per_box", values_ms=dec_untraced, traced=False, trace_error=err,
                                       decoder_input="fp32 golden embedding" if decoder_only else "device encoder", **base))
            return records
        if not decoder_only:
            records.append(make_record("encoder_device", values_ms=enc_traced, traced=True, bitwise_vs_untraced=enc_check,
                                       untraced_ms=stats(enc_untraced), **base))
        records.append(make_record("decoder_device_per_box", values_ms=dec_traced, traced=True,
                                   bitwise_vs_untraced=dec_check, untraced_ms=stats(dec_untraced), **base))
        return records
    finally:
        ttnn.close_device(device)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["device", "python", "served"])
    ap.add_argument("--render", metavar="JSONL", help="print the markdown table from these records")
    ap.add_argument("--profile", choices=["fast", "accurate"], default="fast")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--decoder-only", action="store_true", help="device part: golden embedding in, no encoder (ttsim)")
    ap.add_argument("--url", default="http://127.0.0.1:20000")
    ap.add_argument("--out", help="append the records here as JSON lines")
    ap.add_argument("--tag", default="", help="free-form marker to find this process (not used)")
    a = ap.parse_args()
    if a.render:
        print(render([json.loads(ln) for ln in Path(a.render).read_text().splitlines() if ln.strip()], a.profile), end="")
        return 0
    if not a.part:
        ap.error("--part or --render is required")
    where = where_now()
    if where == "ttsim":
        print("simulator: timings are not hardware latency", flush=True)
    if a.part == "device":
        records = device_part(profile=a.profile, iters=a.iters, where=where, decoder_only=a.decoder_only)
    elif a.part == "python":
        records = [python_part(profile=a.profile, iters=a.iters, where=where)]
    else:
        records = [served_part(a.url, profile=a.profile, iters=a.iters)]
    failed = []
    for r in records:
        r["argv"] = sys.argv
        print(json.dumps(r), flush=True)
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(r) + "\n")
        failed += [f"{r['row']}.{k}" for k in failed_checks(r)]
    if failed:
        print(f"FAIL trace replay differs from the untraced run: {failed}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
