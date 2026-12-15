# SPDX-License-Identifier: Apache-2.0
"""The HTTP contract with a stub model (no device, no weights): routes, error codes, /v1/models, mesh shape."""
import base64
import io
import threading
import time

import numpy as np
import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from tt_medsam.api import Segmentation, check_boxes, load_image  # noqa: E402
from tt_medsam.server import app as server  # noqa: E402


class Stub:
    backend, profile = "stub", "fast"
    device_info = {"backend": "stub"}
    info = {"precision": {"all": "stub"}, "weights": {"repo": "r", "revision": "v"}}

    def __init__(self, cfg, fail_with=None):
        self.closed = False
        self.fail_with = fail_with

    def prepare(self, image, boxes):
        arr = load_image(image)
        h, w = arr.shape[:2]
        return h, w, check_boxes(boxes, h, w)

    def run(self, prepared):
        if self.fail_with:
            raise self.fail_with
        h, w, b = prepared
        masks = np.zeros((len(b), h, w), np.uint8)
        for m, (x0, y0, x1, y1) in zip(masks, b.astype(int)):
            m[y0:y1, x0:x1] = 1
        return Segmentation(h, w, b, masks, np.full(len(b), 0.5, np.float32), np.zeros((len(b), 1, 256, 256), np.float32),
                            {"encoder": 1.0})

    def close(self):
        self.closed = True


def png(h=32, w=48) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray((np.arange(h * w).reshape(h, w) % 256).astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.fixture
def client(monkeypatch):
    made = []
    monkeypatch.setattr(server.state, "model_factory", lambda cfg: made.append(Stub(cfg)) or made[-1])
    monkeypatch.delenv("TT_MESH_SHAPE", raising=False)
    with TestClient(server.app) as c:
        yield c
    assert made and made[0].closed, "shutdown closes the model"


def test_routes_and_health(client):
    assert "/predict" in client.get("/").json()["routes"]
    for path in ("/health", "/v1/health"):
        h = client.get(path).json()
        assert (h["status"], h["backend"], h["profile"]) == ("ok", "stub", "fast")
    info = client.get("/info").json()
    assert {"model", "task", "status", "backend", "profile", "precision", "hardware", "weights", "device", "mesh_shape",
            "input", "output", "boot_ms", "source"} <= set(info)
    assert info["source"]["repo"] == "1c99/medsam-p150"
    assert info["hardware"] == "host CPU (stub backend), no Tenstorrent device"
    assert client.get("/v1/models").json() == {"object": "list", "data": [
        {"id": "Aniketg6/Fine-Tuned-MedSAM", "object": "model", "owned_by": "1c99"}]}


def test_predict_returns_one_mask_per_box_with_timing(client):
    r = client.post("/predict", json={"image": png(), "boxes": [[2, 3, 10, 20], [0, 0, 48, 32]]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["height"], body["width"], len(body["masks"])) == (32, 48, 2)
    assert body["masks"][0]["area_px"] == 8 * 17
    assert {"decode", "model_call", "total", "encoder"} <= set(body["timing_ms"])


@pytest.mark.parametrize("body,code", [
    ({"image": "%%%", "boxes": [[0, 0, 1, 1]]}, 400),
    ({"image": base64.b64encode(b"not an image").decode(), "boxes": [[0, 0, 1, 1]]}, 400),
    ({"image": png(), "boxes": [[10, 10, 5, 5]]}, 400),
    ({"image": png(), "boxes": [[0, 0, 100, 10]]}, 400),
    ({"image": png(), "boxes": []}, 400),
    ({"image": png(), "boxes": [[0, 0, 1, 1]], "multimask": True}, 422),
    ({"boxes": [[0, 0, 1, 1]]}, 422),
])
def test_bad_requests(client, body, code):
    assert client.post("/predict", json=body).status_code == code


def test_inference_failure_is_500_and_non_finite_names_the_field(client, monkeypatch):
    monkeypatch.setattr(server.state.model, "fail_with", FloatingPointError("non-finite values in low_res_logits"))
    r = client.post("/predict", json={"image": png(), "boxes": [[0, 0, 4, 4]]})
    assert r.status_code == 500 and "low_res_logits" in r.json()["detail"]
    monkeypatch.setattr(server.state.model, "fail_with", RuntimeError("device hung"))
    assert client.post("/predict", json={"image": png(), "boxes": [[0, 0, 4, 4]]}).status_code == 500


def test_not_ready_is_503(monkeypatch):
    monkeypatch.setattr(server.state, "ready", False)
    monkeypatch.setattr(server.state, "error", None)
    c = TestClient(server.app)  # no context manager: the lifespan does not run, the model never loads
    assert c.post("/predict", json={"image": png(), "boxes": [[0, 0, 4, 4]]}).status_code == 503
    assert c.get("/health").json()["status"] == "starting"


def test_startup_failure_raises_and_multi_chip_mesh_is_rejected(monkeypatch):
    def boom(cfg):
        raise RuntimeError("no device")

    monkeypatch.setattr(server.state, "model_factory", boom)
    with pytest.raises(RuntimeError, match="no device"):
        with TestClient(server.app):
            pass
    monkeypatch.setenv("TT_MESH_SHAPE", "1x2")
    with pytest.raises(RuntimeError, match="one chip"):
        with TestClient(server.app):
            pass


def test_parse_mesh_shape():
    p = server.parse_mesh_shape
    assert p("1x1") == p("(1, 1)") == p("1,1") == p(None) == (1, 1)
    with pytest.raises(RuntimeError):
        p("one")


def encode(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def test_image_over_the_pixel_cap_is_400_naming_the_cap(client, monkeypatch):
    monkeypatch.setenv("MEDSAM_MAX_PIXELS", "1000")
    r = client.post("/predict", json={"image": png(32, 48), "boxes": [[0, 0, 4, 4]]})
    assert r.status_code == 400 and "MEDSAM_MAX_PIXELS" in r.json()["detail"], r.text


def test_decompression_bomb_is_400(client, monkeypatch):
    from PIL import Image

    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)  # 32 x 48 is over 2x the limit: DecompressionBombError
    r = client.post("/predict", json={"image": png(32, 48), "boxes": [[0, 0, 4, 4]]})
    assert r.status_code == 400, r.text


def test_one_pixel_high_image_is_400(client):
    assert client.post("/predict", json={"image": png(1, 4000), "boxes": [[0, 0, 4, 1]]}).status_code == 400


def test_bad_input_is_rejected_without_waiting_for_the_device(client):
    got = {}
    t = threading.Thread(target=lambda: got.setdefault("r", client.post(
        "/predict", json={"image": png(), "boxes": [[10, 10, 5, 5]]})))
    with server.state.lock:  # the device is busy with another request
        t.start()
        t.join(timeout=10)
        answered = not t.is_alive()
    t.join()
    assert answered, "a bad request waited for the device lock"
    assert got["r"].status_code == 400


def encode_as(img, fmt: str) -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()


def test_16_bit_png_is_400_naming_its_mode(client):
    from PIL import Image

    img = Image.fromarray((np.arange(64 * 64).reshape(64, 64) * 16).astype(np.uint16))
    r = client.post("/predict", json={"image": encode_as(img, "PNG"), "boxes": [[0, 0, 4, 4]]})
    assert r.status_code == 400, r.text
    assert "I;16" in r.json()["detail"] and "8-bit" in r.json()["detail"]


def png_16bit(h: int, w: int, color_type: int) -> bytes:
    """A 16-bit PNG built by hand: Pillow decodes 16-bit RGB(A)/LA to 8-bit modes, so it cannot write one."""
    import struct
    import zlib

    channels = {0: 1, 2: 3, 4: 2, 6: 4}[color_type]
    rows = np.arange(h * w * channels, dtype=">u2").reshape(h, w * channels) * 257
    raw = b"".join(b"\x00" + r.tobytes() for r in rows)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    ihdr = struct.pack(">IIBBBBB", w, h, 16, color_type, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


@pytest.mark.parametrize("color_type", [2, 4, 6])
def test_16_bit_colour_png_is_400_not_silently_truncated(client, color_type):
    # Pillow opens 16-bit RGB/LA/RGBA PNGs as 8-bit modes, so the mode check alone lets them through.
    data = base64.b64encode(png_16bit(32, 32, color_type)).decode()
    r = client.post("/predict", json={"image": data, "boxes": [[0, 0, 4, 4]]})
    assert r.status_code == 400, r.text
    assert "16-bit" in r.json()["detail"] and "8-bit" in r.json()["detail"]


@pytest.mark.parametrize("dtype", [np.int32, np.float32])
def test_pil_image_above_8_bits_is_rejected_naming_its_mode(dtype):
    from PIL import Image

    from tt_medsam.api import InputError

    img = Image.fromarray((np.arange(64 * 64).reshape(64, 64) * 16).astype(dtype))
    with pytest.raises(InputError, match=f"mode {img.mode} is not 8-bit"):
        load_image(img)


@pytest.mark.parametrize("fmt", ["TIFF", "BMP", "GIF", "WEBP"])
def test_image_file_that_is_not_png_or_jpeg_is_400_naming_the_allowed_formats(client, fmt):
    from PIL import Image

    img = Image.fromarray((np.arange(32 * 48).reshape(32, 48) % 256).astype(np.uint8))
    r = client.post("/predict", json={"image": encode_as(img, fmt), "boxes": [[0, 0, 4, 4]]})
    assert r.status_code == 400, r.text
    assert "PNG or JPEG" in r.json()["detail"]


def test_jpeg_is_accepted(client):
    from PIL import Image

    img = Image.fromarray((np.arange(32 * 48).reshape(32, 48) % 256).astype(np.uint8))
    assert client.post("/predict", json={"image": encode_as(img, "JPEG"), "boxes": [[0, 0, 4, 4]]}).status_code == 200


@pytest.mark.parametrize("dtype", [np.uint16, np.float32, np.int64])
def test_array_that_is_not_uint8_is_rejected(dtype):
    from tt_medsam.api import InputError

    with pytest.raises(InputError, match="uint8"):
        load_image(np.full((8, 8), 300, dtype=dtype))


def test_more_boxes_than_the_cap_is_400_naming_the_cap(client, monkeypatch):
    monkeypatch.setenv("MEDSAM_MAX_BOXES", "2")
    r = client.post("/predict", json={"image": png(), "boxes": [[0, 0, 4, 4]] * 3})
    assert r.status_code == 400 and "MEDSAM_MAX_BOXES" in r.json()["detail"], r.text
    assert client.post("/predict", json={"image": png(), "boxes": [[0, 0, 4, 4]] * 2}).status_code == 200


def test_default_box_cap_is_16():
    from tt_medsam.api import InputError

    assert check_boxes([[0, 0, 1, 1]] * 16, 64, 64).shape == (16, 4)
    with pytest.raises(InputError, match="MEDSAM_MAX_BOXES"):
        check_boxes([[0, 0, 1, 1]] * 1_000_000, 64, 64)


def test_check_boxes_rejects_a_box_with_zero_width_in_float32():
    from tt_medsam.api import InputError

    with pytest.raises(InputError, match="x0 < x1"):
        check_boxes([[100, 100, 100.000001, 101]], 512, 512)
    with pytest.raises(InputError, match="y0 < y1"):
        check_boxes([[100, 100, 101, 100.000001]], 512, 512)


def test_body_over_the_limit_with_content_length_is_413(client, monkeypatch):
    monkeypatch.setitem(server.state.config, "max_body_bytes", 1000)
    r = client.post("/predict", content=b"x" * 100_000, headers={"content-type": "application/json"})
    assert r.status_code == 413 and "MEDSAM_MAX_BODY_MB" in r.json()["detail"]


def test_chunked_body_over_the_limit_is_413_before_it_is_parsed(client, monkeypatch):
    monkeypatch.setitem(server.state.config, "max_body_bytes", 1000)

    def chunked():
        for _ in range(100):
            yield b"x" * 1000

    r = client.post("/predict", content=chunked(), headers={"content-type": "application/json"})
    assert r.status_code == 413 and "MEDSAM_MAX_BODY_MB" in r.json()["detail"]
    assert client.post("/predict", json={"image": png(), "boxes": [[0, 0, 4, 4]]}).status_code == 200


def test_health_and_info_answer_while_every_worker_thread_waits_for_the_device(client):
    waiting = [threading.Thread(target=client.post, args=("/predict",),
                                kwargs={"json": {"image": png(), "boxes": [[0, 0, 4, 4]]}}) for _ in range(45)]
    got = {}
    probe = threading.Thread(target=lambda: got.update(health=client.get("/health"), info=client.get("/info")))
    with server.state.lock:  # the device is busy; 45 requests fill the 40-thread pool behind it
        for t in waiting:
            t.start()
        time.sleep(1.0)
        probe.start()
        probe.join(timeout=5)
        answered = not probe.is_alive()
    probe.join()
    for t in waiting:
        t.join()
    assert answered, "/health and /info waited behind /predict calls blocked on the device lock"
    assert got["health"].json()["status"] == "ok" and got["info"].status_code == 200


@pytest.mark.parametrize("sim", [True, False], ids=["ttsim", "device"])
def test_info_says_when_the_tt_backend_runs_on_the_simulator(client, monkeypatch, sim):
    monkeypatch.setattr(server.state.model, "backend", "tt")
    if sim:
        monkeypatch.setenv("TT_METAL_SIMULATOR", "/opt/ttsim/libttsim.so")
    else:
        monkeypatch.delenv("TT_METAL_SIMULATOR", raising=False)
    info = client.get("/info").json()
    assert info["simulator"] is sim
    assert ("simulator" in info["hardware"]) is sim
