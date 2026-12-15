# SPDX-License-Identifier: Apache-2.0
"""cpu_fp32 through the Python API on the shipped samples: the reference.json match, and /predict == model(...).

Needs the checkpoint: MEDSAM_WEIGHTS_DIR (a directory with medsam_vit_b.pth) or MEDSAM_CKPT (the file)."""
import base64
import json
import os
from pathlib import Path

import numpy as np
import pytest

from tt_medsam.api import rle_decode, rle_encode

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
REFS = sorted(SAMPLES.glob("*.reference.json"))
WEIGHTS = os.environ.get("MEDSAM_WEIGHTS_DIR") or os.environ.get("MEDSAM_CKPT")
needs_weights = pytest.mark.skipif(not WEIGHTS, reason="set MEDSAM_WEIGHTS_DIR or MEDSAM_CKPT")


def test_rle_round_trip():
    rng = np.random.default_rng(0)
    for m in (rng.integers(0, 2, (7, 9)).astype(np.uint8), np.ones((3, 4), np.uint8), np.zeros((2, 2), np.uint8)):
        r = rle_encode(m)
        assert sum(r["counts"]) == m.size and (rle_decode(r) == m).all()


@pytest.fixture(scope="module")
def model():
    from tt_medsam import MedSAM

    with MedSAM.from_pretrained(backend="cpu_fp32", weights_dir=WEIGHTS, warmup=False) as m:
        yield m


@needs_weights
@pytest.mark.parametrize("ref_path", REFS, ids=lambda p: p.stem)
def test_cpu_fp32_reproduces_reference_json(model, ref_path):
    ref = json.loads(ref_path.read_text())
    out = model(SAMPLES / ref["input"], [ref["box_xyxy"]])
    d = out.to_dict()["masks"][0]
    assert d["mask_sha256"] == ref["reference"]["mask_sha256"]
    assert d["area_px"] == ref["reference"]["mask_area_px"]
    assert abs(d["iou_pred"] - ref["reference"]["iou_pred"]) < 1e-4
    assert d["mask_rle"] == ref["reference"]["mask_rle"]
    assert out.low_res_logits.shape == (1, 1, 256, 256)


@needs_weights
def test_predict_equals_python_api(model, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from tt_medsam.server import app as server

    ref = json.loads(REFS[0].read_text())
    image = (SAMPLES / ref["input"]).read_bytes()
    boxes = [ref["box_xyxy"], [0, 0, ref["width"], ref["height"]]]
    direct = model(image, boxes).to_dict()
    monkeypatch.setattr(server.state, "model_factory", lambda cfg: model)
    monkeypatch.setattr(model, "close", lambda: None)
    with TestClient(server.app) as c:
        body = c.post("/predict", json={"image": base64.b64encode(image).decode(), "boxes": boxes}).json()
        info = c.get("/info").json()
    assert (info["backend"], info["profile"]) == ("cpu_fp32", "fast")
    strip = lambda d: {k: v for k, v in d.items() if k != "timing_ms"}  # noqa: E731
    assert strip(body) == strip(direct)
    assert len(body["masks"]) == 2


def test_bad_profile_and_backend_are_rejected():
    from tt_medsam import MedSAM

    with pytest.raises(ValueError, match="profile"):
        MedSAM.from_pretrained(profile="medium", backend="cpu_fp32")
    with pytest.raises(ValueError, match="backend"):
        MedSAM.from_pretrained(backend="gpu")
