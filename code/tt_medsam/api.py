# SPDX-License-Identifier: Apache-2.0
"""Python API: ``MedSAM.from_pretrained(...)`` -> ``model(image, boxes)`` -> ``Segmentation``.

The image encoder runs once per call and the mask decoder once per box against that embedding. Preprocessing is
bowang-lab/MedSAM ``pre_CT_MR.py``'s per-slice resize (the recipe of MedSAM's training data; ``MedSAM_Inference.py``
also casts the resized image to uint8) and postprocessing is ``MedSAM_Inference.py``'s (``tt_medsam.host``), for
both backends:

- ``tt``: TTNN on one Blackhole chip (``tt_medsam.tt``), precision from ``tt_medsam.tt.profiles.PROFILES``.
- ``cpu_fp32``: the fp32 CPU reference (``tt_medsam.reference``), the numbers the device is compared against.

``ttnn`` is imported only when the ``tt`` backend is built, so the module and the ``cpu_fp32`` backend work on a
host without tt-metal.
"""

from __future__ import annotations

import hashlib
import io
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ENV_PREFIX = "MEDSAM"
PROFILE_NAMES = ("fast", "accurate")
DEFAULT_PROFILE = "fast"
BACKEND_NAMES = ("tt", "cpu_fp32")
DEFAULT_BACKEND = "tt"
WEIGHTS_FILE = "medsam_vit_b.pth"


class InputError(ValueError):
    """A request the model cannot run (bad image, bad box). The server maps it to HTTP 400."""


def rle_encode(mask: np.ndarray) -> dict:
    """(H, W) 0/1 mask -> {"size": [H, W], "order": "C", "counts": [...]}: run lengths in row-major order,
    alternating 0-runs and 1-runs, starting with a (possibly empty) 0-run."""
    flat = np.ascontiguousarray(mask, dtype=np.uint8).ravel()
    edges = np.flatnonzero(np.diff(flat)) + 1
    bounds = np.concatenate([[0], edges, [flat.size]])
    counts = np.diff(bounds).tolist()
    if flat.size and flat[0] == 1:
        counts = [0] + counts
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "order": "C", "counts": [int(c) for c in counts]}


def rle_decode(rle: dict) -> np.ndarray:
    h, w = rle["size"]
    values = np.arange(len(rle["counts"])) % 2
    return np.repeat(values.astype(np.uint8), rle["counts"]).reshape(h, w)


def mask_sha256(mask: np.ndarray) -> str:
    """sha256 of the (H, W) uint8 0/1 mask bytes, the hash ``samples/*.reference.json`` records."""
    return hashlib.sha256(np.ascontiguousarray(mask, dtype=np.uint8).tobytes()).hexdigest()


@dataclass
class Segmentation:
    """One image's result. ``masks[i]`` answers ``boxes[i]``. ``low_res_logits`` is the decoder output before
    upsampling (kept for agreement checks; not in ``to_dict``)."""

    height: int
    width: int
    boxes: np.ndarray            # (B, 4) float32 xyxy in input-image pixels
    masks: np.ndarray            # (B, H, W) uint8 0/1
    iou_pred: np.ndarray         # (B,) float32, the decoder's IoU head
    low_res_logits: np.ndarray   # (B, 1, 256, 256) float32
    timing_ms: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.boxes)

    def to_dict(self) -> dict:
        return {
            "height": self.height,
            "width": self.width,
            "masks": [
                {
                    "box_xyxy": [float(v) for v in box],
                    "iou_pred": float(iou),
                    "area_px": int(mask.sum()),
                    "mask_sha256": mask_sha256(mask),
                    "mask_rle": rle_encode(mask),
                }
                for box, iou, mask in zip(self.boxes, self.iou_pred, self.masks)
            ],
            "timing_ms": dict(self.timing_ms),
        }


MAX_PIXELS = 3072 * 3072


def max_pixels() -> int:
    """MEDSAM_MAX_PIXELS, else 3072 x 3072. Host preprocessing peaks at about 500 bytes per input pixel."""
    return int(os.environ.get(f"{ENV_PREFIX}_MAX_PIXELS") or MAX_PIXELS)


def _check_pixels(height: int, width: int) -> None:
    if height * width > max_pixels():
        raise InputError(f"image of {width}x{height} pixels exceeds {ENV_PREFIX}_MAX_PIXELS={max_pixels()}")


IMAGE_FORMATS = ("PNG", "JPEG")


def load_image(image: Any) -> np.ndarray:
    """Path or bytes of a PNG or JPEG, PIL image or uint8 array -> (H, W) or (H, W, 3) uint8 array. The image must
    already be windowed to 8 bits (for CT: the abdomen window L40/W400 over the volume, as ``pre_CT_MR.py``); 16-bit
    and float images are refused, not clipped. The pixel count is checked against MEDSAM_MAX_PIXELS from the header,
    before the pixels are decoded."""
    if isinstance(image, np.ndarray):
        arr = image
    else:
        from PIL import Image, UnidentifiedImageError

        try:
            if isinstance(image, (bytes, bytearray)):
                image = Image.open(io.BytesIO(image), formats=IMAGE_FORMATS)
            elif isinstance(image, (str, Path)):
                image = Image.open(image, formats=IMAGE_FORMATS)
            if not isinstance(image, Image.Image):
                raise InputError(f"unsupported image type {type(image).__name__}")
            _check_pixels(image.height, image.width)
            if image.mode.startswith(("I", "F")):  # I;16, I;16B, I, F: convert("RGB") would clip them to 255
                raise InputError(f"image mode {image.mode} is not 8-bit; window it to 8 bits first "
                                 "(CT: level 40 HU, width 400 HU over the volume)")
            if _png_is_16_bit(image):  # Pillow decodes 16-bit RGB/LA/RGBA PNGs to 8-bit modes, dropping the low byte
                raise InputError(f"16-bit {image.mode} PNG is not 8-bit; window it to 8 bits first "
                                 "(CT: level 40 HU, width 400 HU over the volume)")
            if image.mode not in ("L", "RGB"):
                image = image.convert("RGB")
            arr = np.asarray(image)
        except UnidentifiedImageError:
            raise InputError("cannot decode image: not a PNG or JPEG file") from None
        except (OSError, Image.DecompressionBombError) as e:
            raise InputError(f"cannot decode image: {e}") from None
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if not (arr.ndim == 2 or (arr.ndim == 3 and arr.shape[-1] == 3)):
        raise InputError(f"image must be (H, W) or (H, W, 3), got {arr.shape}")
    _check_pixels(*arr.shape[:2])
    if arr.dtype != np.uint8:
        raise InputError(f"image array must be uint8 (8-bit, already windowed), got {arr.dtype}")
    if min(arr.shape[:2]) < 2:
        raise InputError(f"image too small: {arr.shape}")
    return arr


def _png_is_16_bit(image) -> bool:
    """True for a PNG whose samples are 16-bit, read from the decoder's raw mode (e.g. "RGB;16B") before decoding."""
    if getattr(image, "format", None) != "PNG" or not getattr(image, "tile", None):
        return False
    rawmode = image.tile[0][3]
    rawmode = rawmode[0] if isinstance(rawmode, tuple) else rawmode
    return isinstance(rawmode, str) and ";16" in rawmode


MAX_BOXES = 16


def max_boxes() -> int:
    """MEDSAM_MAX_BOXES, else 16: the decoder runs once per box under the device lock."""
    return int(os.environ.get(f"{ENV_PREFIX}_MAX_BOXES") or MAX_BOXES)


def check_boxes(boxes: Any, height: int, width: int) -> np.ndarray:
    """[[x0, y0, x1, y1], ...] in input-image pixels -> (B, 4) float32, with 0 <= x0 < x1 <= W, 0 <= y0 < y1 <= H
    and 1 <= B <= MEDSAM_MAX_BOXES."""
    try:
        b = np.asarray(boxes, dtype=np.float64)
    except (TypeError, ValueError):
        raise InputError("boxes must be a list of [x0, y0, x1, y1]") from None
    if b.ndim == 1 and b.size == 4:
        b = b[None]
    if b.ndim != 2 or b.shape[1] != 4 or len(b) == 0:
        raise InputError(f"boxes must be a non-empty list of [x0, y0, x1, y1], got shape {list(b.shape)}")
    if len(b) > max_boxes():
        raise InputError(f"{len(b)} boxes exceeds {ENV_PREFIX}_MAX_BOXES={max_boxes()}")
    if not np.all(np.isfinite(b)):
        raise InputError("boxes have non-finite values")
    with np.errstate(over="ignore"):
        b = b.astype(np.float32)  # check what the model gets: past float32 range is inf, a sub-ULP width is 0
    ok = (b[:, 0] >= 0) & (b[:, 1] >= 0) & (b[:, 2] <= width) & (b[:, 3] <= height) & (b[:, 0] < b[:, 2]) & (b[:, 1] < b[:, 3])
    if not ok.all():
        raise InputError(f"box {b[~ok][0].tolist()} is not inside the {width}x{height} image with x0 < x1 and y0 < y1")
    return b


def resolve_weights(model_id: str, revision: str, weights_dir: str | os.PathLike | None) -> Path:
    """weights_dir (a directory holding medsam_vit_b.pth, or the file) -> MEDSAM_WEIGHTS_DIR -> the HF snapshot at
    the pinned revision. Every path is checked against the pinned sha256 before it is loaded."""
    from tt_medsam.weights import verify

    local = weights_dir or os.environ.get(f"{ENV_PREFIX}_WEIGHTS_DIR")
    if local:
        p = Path(local)
        return verify(p if p.is_file() else p / WEIGHTS_FILE)
    from huggingface_hub import hf_hub_download

    return verify(Path(hf_hub_download(model_id, WEIGHTS_FILE, revision=revision)))


class _CpuFp32:
    name = "cpu_fp32"

    def __init__(self, checkpoint: Path, profile: str, device_id: int):
        from tt_medsam.reference.model import MedSAMReference

        self.ref = MedSAMReference(checkpoint, precision="fp32")
        self.precision = {"all": "fp32 (torch, CPU)", "profile_ignored": profile}
        self.device_info = {"backend": "cpu_fp32", "device": "cpu"}

    def encode(self, image_1024):
        return self.ref.encode(image_1024)

    def decode(self, embedding, boxes_1024):
        logits, iou = self.ref.decode(embedding, boxes_1024)
        return logits.float().numpy(), iou.float().numpy()[:, 0]

    def close(self):
        self.ref = None


class _Tt:
    name = "tt"

    def __init__(self, checkpoint: Path, profile: str, device_id: int):
        import ttnn

        from tt_medsam.reference.model import MedSAMReference
        from tt_medsam.tt.common import L1_SMALL_SIZE, dispatch_mode, open_device
        from tt_medsam.tt.model import TtMedSAM
        from tt_medsam.tt.profiles import PROFILES

        self._ttnn = ttnn
        p = PROFILES[profile]
        self.precision = {part: {"weights": str(pr.weights).split(".")[-1],
                                 "activations": str(pr.activations).split(".")[-1],
                                 "math_fidelity": str(pr.fidelity).split(".")[-1],
                                 "fp32_dest_acc": pr.fp32_dest_acc, "approx_exp_gelu": pr.approx}
                          for part, pr in (("encoder", p.encoder), ("decoder", p.decoder))}
        self.precision["prompt_encoder"] = "fp32 (host)"
        ref = MedSAMReference(checkpoint, precision="fp32")
        dispatch = dispatch_mode()
        self.device = open_device(device_id)
        try:
            self.model = TtMedSAM(ref, self.device, p)
            grid = self.device.compute_with_storage_grid_size()
            self.device_info = {"backend": "tt", "device_id": device_id, "arch": str(self.device.arch()).split(".")[-1],
                                "grid": [grid.x, grid.y], "dispatch": dispatch, "l1_small_size": L1_SMALL_SIZE}
        except BaseException:
            ttnn.close_device(self.device)
            raise

    def encode(self, image_1024):
        return self.model.encode(image_1024)

    def decode(self, embedding, boxes_1024):
        logits, iou = self.model.decode(embedding, boxes_1024)
        return logits.numpy(), iou.numpy()[:, 0]

    def close(self):
        if self.device is not None:
            self._ttnn.close_device(self.device)
            self.device = None


_BACKENDS = {"cpu_fp32": _CpuFp32, "tt": _Tt}


class MedSAM:
    """MedSAM ViT-B with box prompts. Use as a context manager, or call ``close()``."""

    MODEL_NAME = "medsam-p150"
    ENV_PREFIX = ENV_PREFIX
    DEFAULT_REPO = "Aniketg6/Fine-Tuned-MedSAM"
    DEFAULT_REVISION = "674b6d7927359beb26a5aa51f76d580a9c35720a"
    TASK = "box-prompted medical image segmentation"

    def __init__(self, backend, *, profile: str, weights: dict, boot_ms: float, warmup_ms: float | None):
        self._backend = backend
        self.profile = profile
        self.backend = backend.name
        self.weights = weights
        self.boot_ms = boot_ms
        self.warmup_ms = warmup_ms

    @classmethod
    def from_pretrained(cls, model_id: str | None = None, *, revision: str | None = None, profile: str | None = None,
                        backend: str | None = None, device_id: int | None = None,
                        weights_dir: str | os.PathLike | None = None, warmup: bool | None = None) -> "MedSAM":
        """Weights (sha256-checked), then the device, then one warm-up call on a blank image.

        Defaults: profile from MEDSAM_PROFILE, else "fast"; backend from MEDSAM_BACKEND, else "tt"; device_id from
        TT_DEVICE_ID, else 0; revision from TT_MODEL_WEIGHTS_REVISION, then TT_WEIGHTS_REVISION, else the pin;
        warmup from MEDSAM_WARMUP ("0" skips it), else on."""
        env = os.environ
        profile = profile or env.get(f"{ENV_PREFIX}_PROFILE") or DEFAULT_PROFILE
        backend = backend or env.get(f"{ENV_PREFIX}_BACKEND") or DEFAULT_BACKEND
        if profile not in PROFILE_NAMES:
            raise ValueError(f"profile {profile!r} is not one of {PROFILE_NAMES}")
        if backend not in BACKEND_NAMES:
            raise ValueError(f"backend {backend!r} is not one of {BACKEND_NAMES}")
        device_id = int(env.get("TT_DEVICE_ID") or 0) if device_id is None else device_id
        model_id = model_id or cls.DEFAULT_REPO
        revision = revision or env.get("TT_MODEL_WEIGHTS_REVISION") or env.get("TT_WEIGHTS_REVISION") or cls.DEFAULT_REVISION
        if warmup is None:
            warmup = env.get(f"{ENV_PREFIX}_WARMUP", "1") not in ("0", "false", "none")

        t0 = time.perf_counter()
        from tt_medsam.weights import MEDSAM_VIT_B

        checkpoint = resolve_weights(model_id, revision, weights_dir)
        weights = {"repo": model_id, "revision": revision, "file": WEIGHTS_FILE, "sha256": MEDSAM_VIT_B.sha256,
                   "source": "local" if (weights_dir or env.get(f"{ENV_PREFIX}_WEIGHTS_DIR")) else "hf"}
        impl = _BACKENDS[backend](checkpoint, profile, device_id)
        model = cls(impl, profile=profile, weights=weights, boot_ms=0.0, warmup_ms=None)
        try:
            if warmup:
                t1 = time.perf_counter()
                model(np.zeros((64, 64), dtype=np.uint8), [[8, 8, 56, 56]])
                model.warmup_ms = (time.perf_counter() - t1) * 1e3
        except Exception:
            model.close()
            raise
        model.boot_ms = (time.perf_counter() - t0) * 1e3
        return model

    def __enter__(self) -> "MedSAM":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if self._backend is not None:
            self._backend.close()
            self._backend = None

    @property
    def device_info(self) -> dict:
        return dict(self._backend.device_info) if self._backend is not None else {}

    @property
    def info(self) -> dict:
        return {
            "model": self.MODEL_NAME,
            "task": self.TASK,
            "backend": self.backend,
            "profile": self.profile,
            "precision": self._backend.precision if self._backend is not None else None,
            "weights": dict(self.weights),
            "device": self.device_info,
            "input": {"image": f"8-bit PNG or JPEG, grayscale or RGB, at most {max_pixels()} pixels (MEDSAM_MAX_PIXELS; CT already windowed)",
                      "boxes": f"[[x0, y0, x1, y1], ...] in image pixels, at most {max_boxes()} (MEDSAM_MAX_BOXES)",
                      "batch_size": 1},
            "output": {"masks": "one binary mask per box at the input size, as row-major RLE", "iou_pred": "per box"},
            "boot_ms": self.boot_ms,
            "warmup_ms": self.warmup_ms,
        }

    def prepare(self, image: Any, boxes: Sequence[Sequence[float]]) -> "Prepared":
        """Host only: decode and check the image and boxes, then resize to the 1024 input. Needs no device, so a
        server runs it outside the device lock; bad input fails here, before the device is touched."""
        import torch

        from tt_medsam.host.preprocess import box_to_1024, image_to_input

        t0 = time.perf_counter()
        arr = load_image(image)
        h, w = arr.shape[:2]
        b = check_boxes(boxes, h, w)
        x = torch.from_numpy(image_to_input(arr))
        b1024 = torch.from_numpy(np.stack([box_to_1024(bx, h, w) for bx in b]))
        return Prepared(h, w, b, x, b1024, round((time.perf_counter() - t0) * 1e3, 3))

    def run(self, p: "Prepared") -> Segmentation:
        """The device part: encoder once, decoder once per box, then masks at the input size."""
        from tt_medsam.host.postprocess import logits_to_mask

        if self._backend is None:
            raise RuntimeError("model is closed")
        t1 = time.perf_counter()
        embedding = self._backend.encode(p.image_1024)
        t2 = time.perf_counter()
        logits, iou = self._backend.decode(embedding, p.boxes_1024)
        t3 = time.perf_counter()
        logits = np.ascontiguousarray(logits, dtype=np.float32)
        iou = np.ascontiguousarray(iou, dtype=np.float32)
        for name, arr_out in (("low_res_logits", logits), ("iou_pred", iou)):
            if not np.all(np.isfinite(arr_out)):
                raise FloatingPointError(f"non-finite values in {name}")
        masks = logits_to_mask(logits, p.height, p.width)
        t4 = time.perf_counter()
        ms = lambda a, z: round((z - a) * 1e3, 3)  # noqa: E731
        timing = {"preprocess": p.preprocess_ms, "encoder": ms(t1, t2), "decoder": ms(t2, t3),
                  "decoder_per_box": round(ms(t2, t3) / len(p.boxes), 3), "postprocess": ms(t3, t4),
                  "e2e": round(p.preprocess_ms + ms(t1, t4), 3)}
        return Segmentation(p.height, p.width, p.boxes, masks, iou, logits, timing)

    def __call__(self, image: Any, boxes: Sequence[Sequence[float]]) -> Segmentation:
        if self._backend is None:
            raise RuntimeError("model is closed")
        return self.run(self.prepare(image, boxes))


@dataclass(frozen=True)
class Prepared:
    """``MedSAM.prepare`` output: the checked request and its 1024 x 1024 model input."""

    height: int
    width: int
    boxes: np.ndarray       # (B, 4) float32 xyxy in input-image pixels
    image_1024: Any         # torch (1, 3, 1024, 1024) float32 in [0, 1]
    boxes_1024: Any         # torch (B, 4) float32 xyxy in 1024 space
    preprocess_ms: float
