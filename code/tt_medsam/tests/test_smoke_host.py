# SPDX-License-Identifier: Apache-2.0
"""server/smoke_test.py against a live uvicorn server whose model is a stub that returns the shipped sample's
reference mask: the multi-box /predict (--boxes) and the over-limit requests (--check-limits)."""
import argparse
import json
import socket
import threading
import time

import numpy as np
import pytest

pytest.importorskip("fastapi")
uvicorn = pytest.importorskip("uvicorn")

from tt_medsam.api import Segmentation, check_boxes, load_image, rle_decode  # noqa: E402
from tt_medsam.server import app as server  # noqa: E402
from tt_medsam.server import smoke_test  # noqa: E402

REF = json.loads(smoke_test.DEFAULT_SAMPLE.read_text())


class ReferenceStub:
    backend, profile = "stub", "fast"
    device_info = {"backend": "stub"}
    info = {"precision": {"all": "stub"}, "weights": {"repo": "r", "revision": "v"}}

    def __init__(self, cfg):
        pass

    def prepare(self, image, boxes):
        arr = load_image(image)
        h, w = arr.shape[:2]
        return h, w, check_boxes(boxes, h, w)

    iou_offset = 0.0

    def masks(self, h, w, b):
        """Box 0 gets the reference mask; box i > 0 also gets row i set, so every box has its own mask."""
        mask = rle_decode(REF["reference"]["mask_rle"]).astype(np.uint8)
        out = np.repeat(mask[None], len(b), 0)
        for i in range(1, len(b)):
            out[i, i] = 1
        return out

    def run(self, prepared):
        h, w, b = prepared
        iou = np.full(len(b), REF["reference"]["iou_pred"] + self.iou_offset, np.float32)
        return Segmentation(h, w, b, self.masks(h, w, b), iou, np.zeros((len(b), 1, 256, 256), np.float32), {"encoder": 1.0})

    def close(self):
        pass


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def live(monkeypatch):
    def serve(stub):
        monkeypatch.setattr(server.state, "model_factory", stub)
        monkeypatch.delenv("TT_MESH_SHAPE", raising=False)
        port = free_port()
        srv = uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1", port=port, lifespan="on", log_level="warning"))
        t = threading.Thread(target=srv.run, daemon=True)
        t.start()
        started.append((srv, t))
        deadline = time.time() + 20
        while not srv.started and time.time() < deadline:
            time.sleep(0.05)
        return f"http://127.0.0.1:{port}"

    started = []
    yield serve
    for srv, t in started:
        srv.should_exit = True
        t.join(10)


def args(url, **kw):
    a = dict(url=url, wait=20.0, timeout=60.0, expect_backend=None, profile=None, manifest=None,
             sample=str(smoke_test.DEFAULT_SAMPLE), out=None, boxes=1, check_limits=False,
             max_boxes=16, max_pixels=3072 * 3072)
    a.update(kw)
    return argparse.Namespace(**a)


def test_three_box_predict_returns_three_masks_and_box_0_is_gated(live):
    ok, msg, result = smoke_test.run(args(live(ReferenceStub), boxes=3))
    assert ok, msg
    assert len(result["boxes"]) == 3
    assert result["boxes"][0]["box_xyxy"] == pytest.approx(REF["box_xyxy"])
    assert result["mask_dice_vs_fp32"] == 1.0


class DuplicateBox0Stub(ReferenceStub):
    def masks(self, h, w, b):
        return np.repeat(rle_decode(REF["reference"]["mask_rle"]).astype(np.uint8)[None], len(b), 0)


class IouOffStub(ReferenceStub):
    iou_offset = 0.05


def test_multi_box_fails_when_every_box_gets_the_box_0_mask(live):
    ok, msg, _ = smoke_test.run(args(live(DuplicateBox0Stub), boxes=3))
    assert not ok
    assert "distinct" in msg


def test_box_0_iou_pred_is_gated_against_the_fp32_reference(live):
    ok, msg, _ = smoke_test.run(args(live(IouOffStub)))
    assert not ok
    assert "iou_pred" in msg


def test_grown_boxes_stay_inside_an_image_whose_box_touches_the_edge(live, tmp_path):
    ref = dict(REF, box_xyxy=[REF["width"] - 40.0, REF["height"] - 40.0, REF["width"] - 1.0, REF["height"] - 1.0])
    (tmp_path / REF["input"]).write_bytes((smoke_test.DEFAULT_SAMPLE.parent / REF["input"]).read_bytes())
    sample = tmp_path / smoke_test.DEFAULT_SAMPLE.name
    sample.write_text(json.dumps(ref))
    ok, msg, result = smoke_test.run(args(live(ReferenceStub), sample=str(sample), boxes=3))
    assert ok, msg
    assert all(b["box_xyxy"][2] <= REF["width"] and b["box_xyxy"][3] <= REF["height"] for b in result["boxes"])


class PerBoxStub(ReferenceStub):
    """Identical boxes get identical masks; each distinct box after box 0 gets its own extra row."""

    def masks(self, h, w, b):
        mask = rle_decode(REF["reference"]["mask_rle"]).astype(np.uint8)
        out = np.repeat(mask[None], len(b), 0)
        first = {}
        for i, box in enumerate(np.asarray(b).tolist()):
            j = first.setdefault(tuple(box), i)
            if j:
                out[i, j] = 1
        return out


def test_box_that_fills_the_image_passes_when_its_identical_grown_boxes_get_one_mask(live, tmp_path):
    ref = dict(REF, box_xyxy=[0.0, 0.0, float(REF["width"]), float(REF["height"])])
    (tmp_path / REF["input"]).write_bytes((smoke_test.DEFAULT_SAMPLE.parent / REF["input"]).read_bytes())
    sample = tmp_path / smoke_test.DEFAULT_SAMPLE.name
    sample.write_text(json.dumps(ref))
    ok, msg, result = smoke_test.run(args(live(PerBoxStub), sample=str(sample), boxes=3))
    assert ok, msg
    assert len({tuple(b["box_xyxy"]) for b in result["boxes"]}) == 1


def test_per_box_stub_passes_the_distinct_mask_check_on_the_shipped_sample(live):
    ok, msg, _ = smoke_test.run(args(live(PerBoxStub), boxes=3))
    assert ok, msg


def test_over_limit_requests_are_refused_by_the_server(live):
    ok, msg, result = smoke_test.run(args(live(ReferenceStub), check_limits=True))
    assert ok, msg
    assert result["limits"] == {"too_many_boxes": 400, "too_many_pixels": 400, "body_over_limit": 413}


def test_check_limits_fails_when_the_server_accepts_more_boxes_than_the_cap(live, monkeypatch):
    monkeypatch.setenv("MEDSAM_MAX_BOXES", "1000")
    ok, msg, result = smoke_test.run(args(live(ReferenceStub), check_limits=True))
    assert not ok
    assert "too_many_boxes" in msg
