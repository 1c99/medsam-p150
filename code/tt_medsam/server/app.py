# SPDX-License-Identifier: Apache-2.0
"""ASGI app of medsam-p150: box-prompted segmentation on one Tenstorrent Blackhole p150, bound to :class:`MedSAM`.

Served by tt-model-manager as ``kind: tt-dit-server``::

    python -m uvicorn --host 0.0.0.0 --port 20000 --lifespan on tt_medsam.server.app:app

Routes: ``GET /``, ``/health`` and ``/v1/health`` (always 200), ``/info``, ``/v1/models`` (stub), ``POST /predict``.
Errors: 400 bad input, 413 body over MEDSAM_MAX_BODY_MB, 422 schema, 503 starting, 500 inference failure.
Everything that touches the device happens in the lifespan (weights -> device -> warm-up), so uvicorn's
``Application startup complete`` means ready. A startup failure raises and uvicorn exits non-zero; there is no CPU fallback. SIGTERM closes the model under the lock.
Importing this module has no side effects beyond importing fastapi and pydantic.

Environment (read in the lifespan): ``MEDSAM_BACKEND`` (tt | cpu_fp32), ``MEDSAM_PROFILE`` (fast | accurate),
``MEDSAM_WEIGHTS_DIR``, ``MEDSAM_WARMUP`` (0 skips), ``MEDSAM_MAX_BODY_MB`` (default 64), ``MEDSAM_MAX_PIXELS``
(default 3072 x 3072), ``MEDSAM_MAX_BOXES`` (default 16), ``HF_MODEL``,
``TT_MODEL_WEIGHTS_REVISION`` then ``TT_WEIGHTS_REVISION``, ``TT_DEVICE_ID``, ``TT_MESH_SHAPE`` (1x1 only),
``MEDSAM_DISPATCH`` (auto | eth | worker, default auto = worker, read when the device opens).

Host tests replace the model: ``app.state.medsam.model_factory = Stub`` before ``TestClient(app)``.
"""
import base64
import binascii
import logging
import os
import re
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

MODEL_NAME = "medsam-p150"
TASK = "box-prompted medical image segmentation (MedSAM ViT-B)"
HARDWARE = "Tenstorrent Blackhole p150 (single chip) via tt-nn"
OWNER = "1c99"
log = logging.getLogger("tt_medsam.server")

_SHAPE_RE = re.compile(r"^\s*[\(\[]?\s*(\d+)\s*[xX,]\s*(\d+)\s*[\)\]]?\s*$")


def parse_mesh_shape(value: Optional[str]) -> tuple:
    """``"1x1"`` / ``"(1, 1)"`` / ``"1,1"`` -> ``(1, 1)``; unset -> ``(1, 1)``."""
    if value is None or not value.strip():
        return (1, 1)
    m = _SHAPE_RE.match(value)
    if not m:
        raise RuntimeError(f"TT_MESH_SHAPE={value!r} is not a mesh shape; expected '1x1', '(1, 1)' or '1,1'")
    return (int(m.group(1)), int(m.group(2)))


class PredictRequest(BaseModel):
    """``image``: base64 of a PNG or JPEG file (other formats get a 400), 8-bit (16-bit and float modes get a 400),
    CT already windowed.
    ``boxes``: ``[[x0, y0, x1, y1], ...]`` in image pixels; one mask per box, the encoder runs once."""

    model_config = ConfigDict(extra="forbid")
    image: str
    boxes: List[List[float]]


def config_from_env(env=None) -> Dict[str, Any]:
    env = os.environ if env is None else env
    from tt_medsam.api import DEFAULT_BACKEND, DEFAULT_PROFILE, MedSAM

    return {
        "model_id": env.get("HF_MODEL") or MedSAM.DEFAULT_REPO,
        "revision": env.get("TT_MODEL_WEIGHTS_REVISION") or env.get("TT_WEIGHTS_REVISION") or MedSAM.DEFAULT_REVISION,
        "weights_dir": env.get("MEDSAM_WEIGHTS_DIR") or None,
        "backend": env.get("MEDSAM_BACKEND") or DEFAULT_BACKEND,
        "profile": env.get("MEDSAM_PROFILE") or DEFAULT_PROFILE,
        "device_id": int(env.get("TT_DEVICE_ID") or 0),
        "mesh_shape": parse_mesh_shape(env.get("TT_MESH_SHAPE")),
        "max_body_bytes": int(float(env.get("MEDSAM_MAX_BODY_MB") or 64) * (1 << 20)),
    }


def default_model_factory(cfg: Dict[str, Any]):
    from tt_medsam.api import MedSAM

    return MedSAM.from_pretrained(cfg["model_id"], revision=cfg["revision"], profile=cfg["profile"],
                                  backend=cfg["backend"], device_id=cfg["device_id"], weights_dir=cfg["weights_dir"])


@dataclass
class ServerState:
    model_factory: Callable[[Dict[str, Any]], Any] = default_model_factory
    model: Any = None
    ready: bool = False
    error: Optional[str] = None
    config: Dict[str, Any] = field(default_factory=dict)
    boot_ms: Optional[float] = None
    lock: Any = field(default_factory=threading.Lock)  # one chip, batch 1
    host_lock: Any = field(default_factory=threading.Lock)  # one host preprocessing at a time bounds its memory

    def status(self) -> str:
        return "ok" if self.ready else ("error" if self.error else "starting")


state = ServerState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = config_from_env()
    if cfg["mesh_shape"] != (1, 1):
        raise RuntimeError(f"TT_MESH_SHAPE={cfg['mesh_shape']}: {MODEL_NAME} runs on exactly one chip (1x1)")
    state.config, state.ready, state.error = cfg, False, None
    log.info("Loading %s: backend=%s profile=%s weights=%s@%s", MODEL_NAME, cfg["backend"], cfg["profile"],
             cfg["model_id"], cfg["revision"])
    t0 = time.perf_counter()
    try:
        state.model = state.model_factory(cfg)
    except Exception as e:  # no silent CPU fallback: uvicorn exits non-zero
        state.error = f"{type(e).__name__}: {e}"
        log.exception("startup failed")
        raise
    state.boot_ms = (time.perf_counter() - t0) * 1e3
    state.ready = True
    log.info("%s ready in %.1f s (%s)", MODEL_NAME, state.boot_ms / 1e3, getattr(state.model, "device_info", None))
    try:
        yield
    finally:
        state.ready = False
        model, state.model = state.model, None
        if model is not None:
            log.info("Closing the model and the device")
            with state.lock:
                model.close()


app = FastAPI(title=MODEL_NAME, version="0.1.0", lifespan=lifespan,
              description=f"{TASK} on one Tenstorrent Blackhole p150. Not an OpenAI-compatible API.")
app.state.medsam = state


class _BodyLimit:
    """413 once a request body passes the limit, counted as it is received, so a chunked upload with no
    Content-Length is cut off too. The limit allows the base64 overhead of a MEDSAM_MAX_BODY_MB image."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        limit = (state.config or {}).get("max_body_bytes")
        if scope["type"] != "http" or not limit:
            return await self.app(scope, receive, send)
        limit = limit * 4 // 3 + 4096
        length = dict(scope.get("headers") or []).get(b"content-length", b"")
        if length.isdigit() and int(length) > limit:
            return await _too_large(scope, send, length.decode())
        chunks, total, more = [], 0, True
        while more:
            msg = await receive()
            if msg["type"] != "http.request":
                return
            chunks.append(msg.get("body", b""))
            total += len(chunks[-1])
            if total > limit:
                return await _too_large(scope, send, f"over {total}")
            more = msg.get("more_body", False)
        body, replayed = b"".join(chunks), False

        async def replay():
            nonlocal replayed
            if replayed:
                return await receive()
            replayed = True
            return {"type": "http.request", "body": body, "more_body": False}

        await self.app(scope, replay, send)


async def _too_large(scope, send, size: str):
    resp = JSONResponse(status_code=413, content={"detail": f"request body of {size} bytes exceeds MEDSAM_MAX_BODY_MB"})
    await resp(scope, None, send)


app.add_middleware(_BodyLimit)


def _backend_profile() -> Dict[str, Any]:
    m = state.model
    if m is not None:
        return {"backend": getattr(m, "backend", None), "profile": getattr(m, "profile", None)}
    return {"backend": state.config.get("backend"), "profile": state.config.get("profile")}


@app.get("/")
async def root() -> dict:
    return {"model": MODEL_NAME, "routes": ["/health", "/v1/health", "/info", "/v1/models", "/predict"], "docs": "/docs"}


@app.get("/health")
async def health() -> dict:
    """Always 200: ``ok`` when ready, ``starting`` before, ``error`` if the boot failed. The probe routes are
    ``async`` (event loop), so they answer while every worker thread waits for the device lock in /predict."""
    m = state.model
    return {"status": state.status(), "model": MODEL_NAME, **_backend_profile(),
            "device": getattr(m, "device_info", None) if m is not None else None, "error": state.error}


@app.get("/v1/health")
async def v1_health() -> dict:
    return await health()


@app.get("/v1/models")
async def v1_models() -> dict:
    """OpenAI-shaped stub so probes do not 404. This is not a chat API."""
    from tt_medsam.api import MedSAM

    return {"object": "list", "data": [{"id": state.config.get("model_id") or MedSAM.DEFAULT_REPO, "object": "model",
                                        "owned_by": OWNER}]}


@app.get("/info")
async def info() -> dict:
    from tt_medsam import PACKAGE_REPO
    from tt_medsam.api import MedSAM

    m = state.model
    minfo = dict(getattr(m, "info", {}) or {}) if m is not None else {}
    bp = _backend_profile()
    simulator = bp["backend"] == "tt" and bool(os.environ.get("TT_METAL_SIMULATOR"))
    hardware = HARDWARE if bp["backend"] == "tt" else f"host CPU ({bp['backend']} backend), no Tenstorrent device"
    if simulator:
        hardware += " on the ttsim simulator (TT_METAL_SIMULATOR), not a physical card"
    return {
        "model": MODEL_NAME, "task": TASK, "status": state.status(), **bp,
        "precision": minfo.get("precision"), "hardware": hardware, "simulator": simulator,
        "weights": minfo.get("weights") or {"repo": state.config.get("model_id") or MedSAM.DEFAULT_REPO,
                                            "revision": state.config.get("revision") or MedSAM.DEFAULT_REVISION},
        "device": minfo.get("device"), "mesh_shape": os.environ.get("TT_MESH_SHAPE", "1x1"),
        "input": minfo.get("input"), "output": minfo.get("output"), "boot_ms": state.boot_ms,
        "warmup_ms": minfo.get("warmup_ms"), "source": {"repo": PACKAGE_REPO, "license": "Apache-2.0"},
    }


def _decode_image(b64: str, max_bytes: int) -> bytes:
    try:
        raw = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=400, detail="image is not valid base64") from None
    if not raw:
        raise HTTPException(status_code=400, detail="image is empty")
    if len(raw) > max_bytes:
        raise HTTPException(status_code=400, detail=f"image of {len(raw)} bytes exceeds MEDSAM_MAX_BODY_MB")
    return raw


@app.post("/predict")
def predict(req: PredictRequest) -> dict:
    """One image and its boxes -> ``Segmentation.to_dict()`` + ``timing_ms``. Sync handler (worker thread).
    Host preprocessing (decode, checks, resize) runs before the device lock, one request at a time; the device lock
    serializes ``run``."""
    from tt_medsam.api import InputError

    if not state.ready:
        raise HTTPException(status_code=503, detail="model is still starting" if not state.error
                            else f"model failed to start: {state.error}")
    t0 = time.perf_counter()
    raw = _decode_image(req.image, state.config.get("max_body_bytes") or (64 << 20))
    t1 = time.perf_counter()
    try:
        with state.host_lock:
            prepared = state.model.prepare(raw, req.boxes)
        t_wait = time.perf_counter()
        with state.lock:
            t_run = time.perf_counter()
            out = state.model.run(prepared)
    except InputError as e:
        raise HTTPException(status_code=400, detail=str(e)) from None
    except FloatingPointError as e:
        log.error("non-finite output: %s", e)
        raise HTTPException(status_code=500, detail=f"inference failed: {e}") from None
    except Exception as e:  # noqa: BLE001 -- a device / runtime failure
        log.exception("inference failed")
        raise HTTPException(status_code=500, detail=f"inference failed: {type(e).__name__}: {e}") from None
    t2 = time.perf_counter()
    body = out.to_dict()
    timing = dict(body.get("timing_ms") or {})
    timing.update({"decode": round((t1 - t0) * 1e3, 3), "lock_wait": round((t_run - t_wait) * 1e3, 3),
                   "model_call": round((t2 - t_run) * 1e3, 3),
                   "total": round((time.perf_counter() - t0) * 1e3, 3)})
    body["timing_ms"] = timing
    return body
