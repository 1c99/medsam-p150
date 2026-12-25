"""MedSAM adapter of cleanroom_v2.py: the e2e cases of test_e2e_device.py, with its metrics.

Every item goes through the production `MedSAM.__call__` (prepare, encoder, decoder per box, masks at input size).
ref_fp32 is the cpu_fp32 backend; ref_bf16 is MedSAMReference(precision="bf16"), the upstream modules after
`.to(torch.bfloat16)` with bfloat16 image input (the prompt encoder stays float32 because upstream `_pe_encoding`
casts its coordinates to float32). The sample is the shipped slice with the test's two boxes (box 0 is gated); gate and
heldout are the first 2 slices (MEDSAM_E2E_LIMIT default) of each split of eval/splits.json, boxed from the label."""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from tt_medsam import MedSAM
from tt_medsam._vendor.tt_med_common import gates_v2, refmanifest  # noqa: F401  (used by cleanroom_v2.py)

PORT = "medsam-p150"
PROFILES = ("fast", "accurate")
SPLITS = ("sample", "gate", "heldout")
METRICS = {"sample": ("mask_dice_vs_fp32", "logits_pcc_vs_fp32", "iou_pred_abs_err_vs_fp32"),
           "gate": ("mask_dice_vs_fp32_min", "logits_pcc_vs_fp32_min", "mean_abs_delta_dsc",
                    "iou_pred_abs_err_vs_fp32_max"),
           "heldout": ("mask_dice_vs_fp32_min", "logits_pcc_vs_fp32_min", "mean_abs_delta_dsc",
                       "iou_pred_abs_err_vs_fp32_max")}
ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "code" / "tt_medsam" / "samples"
LIMIT = 2


@dataclass(frozen=True)
class Item:
    id: str
    image: np.ndarray
    boxes: tuple[tuple[float, ...], ...]
    gt: np.ndarray | None


@dataclass(frozen=True)
class Split:
    name: str
    items: tuple[Item, ...]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(i.id for i in self.items)

    def describe(self) -> dict:
        return {"n": len(self.items), "items": [{"id": i.id, "boxes_xyxy": [list(b) for b in i.boxes],
                                                 "image_sha256": hashlib.sha256(i.image.tobytes()).hexdigest()}
                                                for i in self.items]}


def _box_from_mask(gt: np.ndarray) -> tuple[float, ...]:
    """box_1024_from_mask of a mask, in the pixels of that mask."""
    from tt_medsam.host.preprocess import box_1024_from_mask

    h, w = gt.shape
    b = box_1024_from_mask(gt)
    return float(b[0]) * w / 1024, float(b[1]) * h / 1024, float(b[2]) * w / 1024, float(b[3]) * h / 1024


def load_split(split: str) -> Split:
    from tt_medsam.api import load_image

    if split == "sample":
        gt = load_image(SAMPLES / "spleen_10_z026.gt.png") > 0
        h, w = gt.shape
        x0, y0, x1, y1 = box = _box_from_mask(gt)
        boxes = (box, (max(0.0, x0 - 16), max(0.0, y0 - 16), min(float(w), x1 + 16), min(float(h), y1 + 16)))
        return Split(split, (Item("spleen_10_z026", load_image(SAMPLES / "spleen_10_z026.png"), boxes, None),))
    from tt_medsam.data.msd_spleen import load_case

    items = []
    for s in json.loads((ROOT / "eval" / "splits.json").read_text())[split]["samples"][:LIMIT]:
        case = load_case(s["case"])
        image, gt = case.image_u8[s["z"]], case.label[s["z"]] > 0
        items.append(Item(s["id"], image, (_box_from_mask(gt),), gt))
    return Split(split, tuple(items))


def _run_all(model: MedSAM, s: Split) -> dict[str, torch.Tensor]:
    out = {}
    for k, item in enumerate(s.items):
        seg = model(item.image, [list(b) for b in item.boxes])
        out[f"{k}.logits"] = torch.from_numpy(np.asarray(seg.low_res_logits, np.float32))
        out[f"{k}.iou"] = torch.from_numpy(np.asarray(seg.iou_pred, np.float32))
        out[f"{k}.mask"] = torch.from_numpy(np.asarray(seg.masks).astype(np.float32))
    return out


class _CpuBf16:
    name = "cpu_bf16"

    def __init__(self, checkpoint: Path):
        from tt_medsam.reference.model import MedSAMReference

        self.ref = MedSAMReference(checkpoint, precision="bf16")
        self.precision = {"all": "bf16 (torch, CPU), prompt encoder fp32"}
        self.device_info = {"backend": "cpu_bf16", "device": "cpu"}

    def encode(self, image_1024):
        return self.ref.encode(image_1024)

    def decode(self, embedding, boxes_1024):
        logits, iou = self.ref.decode(embedding, boxes_1024)
        return logits.float().numpy(), iou.float().numpy()[:, 0]

    def close(self) -> None:
        self.ref = None


def reference(dtype: torch.dtype):
    model = MedSAM.from_pretrained(backend="cpu_fp32", warmup=False)
    if dtype == torch.bfloat16:
        from tt_medsam.api import resolve_weights

        model._backend = _CpuBf16(resolve_weights(MedSAM.DEFAULT_REPO, MedSAM.DEFAULT_REVISION, None))
        model.backend = model._backend.name
    return lambda s: _run_all(model, s)


@contextmanager
def device(profile: str):
    with MedSAM.from_pretrained(backend="tt", profile=profile) as m:
        yield lambda s: _run_all(m, s)


def _dice(a, b) -> float:
    a, b = np.asarray(a).astype(bool), np.asarray(b).astype(bool)
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2 * (a & b).sum() / s)


def _pcc(a, b) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return 1.0 if np.array_equal(a, b) else float(np.corrcoef(a, b)[0, 1])


def metrics(out: dict, ref: dict, s: Split) -> dict[str, float]:
    """The metrics of test_e2e_device.py, of `out` against ref_fp32 (the sample's are box 0's)."""
    if s.name == "sample":
        return {"mask_dice_vs_fp32": _dice(out["0.mask"][0], ref["0.mask"][0]),
                "logits_pcc_vs_fp32": _pcc(out["0.logits"][:1], ref["0.logits"][:1]),
                "iou_pred_abs_err_vs_fp32": abs(float(out["0.iou"][0]) - float(ref["0.iou"][0]))}
    rows = []
    for k, item in enumerate(s.items):
        rows.append({"mask": _dice(out[f"{k}.mask"][0], ref[f"{k}.mask"][0]),
                     "pcc": _pcc(out[f"{k}.logits"], ref[f"{k}.logits"]),
                     "ddsc": abs(_dice(item.gt, out[f"{k}.mask"][0]) - _dice(item.gt, ref[f"{k}.mask"][0])),
                     "iou": abs(float(out[f"{k}.iou"][0]) - float(ref[f"{k}.iou"][0]))})
    return {"mask_dice_vs_fp32_min": float(np.min([r["mask"] for r in rows])),
            "logits_pcc_vs_fp32_min": float(np.min([r["pcc"] for r in rows])),
            "mean_abs_delta_dsc": float(np.mean([r["ddsc"] for r in rows])),
            "iou_pred_abs_err_vs_fp32_max": float(np.max([r["iou"] for r in rows]))}


def synthetic_split(split: str) -> Split:
    n = 1 if split == "sample" else 2
    gt = np.zeros((8, 8), bool)
    gt[2:5, 2:6] = True
    return Split(split, tuple(Item(f"x{i}", np.zeros((8, 8), np.uint8), ((0, 0, 4, 4),), gt) for i in range(n)))


def synthetic_outputs(split: str) -> dict[str, torch.Tensor]:
    g, out = torch.Generator().manual_seed(0), {}
    for k in range(len(synthetic_split(split).items)):
        out[f"{k}.logits"] = torch.randn(2, 1, 16, 16, generator=g)
        out[f"{k}.iou"] = torch.rand(2, generator=g)
        out[f"{k}.mask"] = (torch.rand(2, 8, 8, generator=g) > 0.5).float()
    return out
