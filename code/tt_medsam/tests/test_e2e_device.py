# SPDX-License-Identifier: Apache-2.0
"""End to end on the device through the production path (MedSAM.from_pretrained + __call__, tt backend), compared
with the cpu_fp32 backend on the same inputs. Gates: test_e2e_device.gates.json (frozen, never loosened).

- sample: the shipped sample against its .reference.json (no dataset needed), with a second box in the same call:
  box 0's logits and IoU must be bit-identical to decoding box 0 alone against the same embedding.
- gate / heldout: the first MEDSAM_E2E_LIMIT slices (default 2) of each split of eval/splits.json (MEDSAM_SPLITS),
  MSD Task09_Spleen under MEDSAM_DATA. Skipped when either is missing, failed instead with MEDSAM_REQUIRE_DATA=1.
- MEDSAM_E2E_OUT: append every gate check and every measured slice to this jsonl file.

    MEDSAM_PROFILE=fast MEDSAM_WEIGHTS_DIR=... pytest -m device code/tt_medsam/tests/test_e2e_device.py
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.device
ttnn = pytest.importorskip("ttnn")

HERE = Path(__file__).resolve().parent
GATES = json.loads((HERE / "test_e2e_device.gates.json").read_text())["gates"]
SAMPLES = HERE.parent / "samples"
SPLITS = Path(os.environ.get("MEDSAM_SPLITS") or HERE.parents[2] / "eval" / "splits.json")
LIMIT = int(os.environ.get("MEDSAM_E2E_LIMIT") or 2)
OUT = os.environ.get("MEDSAM_E2E_OUT")


def record(**row):
    if OUT:
        from tt_medsam.api import DEFAULT_PROFILE

        with open(OUT, "a") as f:
            f.write(json.dumps({"profile": os.environ.get("MEDSAM_PROFILE") or DEFAULT_PROFILE, **row}) + "\n")


def dice(a, b):
    a, b = a.astype(bool), b.astype(bool)
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2 * (a & b).sum() / s)


def pcc(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return 1.0 if np.array_equal(a, b) else float(np.corrcoef(a, b)[0, 1])


def missing(what: str):
    if os.environ.get("MEDSAM_REQUIRE_DATA") == "1":
        pytest.fail(f"{what} (MEDSAM_REQUIRE_DATA=1)")
    pytest.skip(what)


def check(key, value):
    g = GATES[key]
    ok = value >= g["threshold"] if g["direction"] == "min" else value <= g["threshold"]
    record(kind="gate", key=key, value=float(value), threshold=g["threshold"], direction=g["direction"], passed=bool(ok))
    assert ok, f"{key} = {value:.6f} fails {g['direction']} {g['threshold']}"


@pytest.fixture(scope="module")
def models():
    from tt_medsam import MedSAM

    with MedSAM.from_pretrained(backend="tt") as tt, MedSAM.from_pretrained(backend="cpu_fp32", warmup=False) as ref:
        yield tt, ref


def test_sample(models, monkeypatch):
    tt, ref_model = models
    ref = json.loads((SAMPLES / "spleen_10_z026.reference.json").read_text())
    from tt_medsam.api import rle_decode

    image, (x0, y0, x1, y1) = SAMPLES / ref["input"], ref["box_xyxy"]
    boxes = [ref["box_xyxy"], [max(0.0, x0 - 16), max(0.0, y0 - 16), min(float(ref["width"]), x1 + 16),
                               min(float(ref["height"]), y1 + 16)]]
    embedding = {}
    encode = tt._backend.encode
    monkeypatch.setattr(tt._backend, "encode", lambda x: embedding.setdefault("e", encode(x)))
    out = tt(image, boxes)
    want = ref_model(image, boxes)
    check("sample.mask_dice_vs_fp32", dice(out.masks[0], rle_decode(ref["reference"]["mask_rle"])))
    check("sample.logits_pcc_vs_fp32", pcc(out.low_res_logits[:1], want.low_res_logits[:1]))
    check("sample.iou_pred_abs_err_vs_fp32", abs(float(out.iou_pred[0]) - float(want.iou_pred[0])))
    alone, iou_alone = tt._backend.decode(embedding["e"], tt.prepare(image, boxes[:1]).boxes_1024)
    assert np.array_equal(out.low_res_logits[0], alone[0]) and out.iou_pred[0] == iou_alone[0], \
        "box 0 decoded with a second box differs from box 0 decoded alone"
    for i in range(len(boxes)):
        row = {"mask_dice_vs_fp32": dice(out.masks[i], want.masks[i]),
               "logits_pcc_vs_fp32": pcc(out.low_res_logits[i], want.low_res_logits[i]),
               "iou_pred": float(out.iou_pred[i]), "iou_pred_fp32": float(want.iou_pred[i]),
               "iou_pred_abs_err_vs_fp32": abs(float(out.iou_pred[i]) - float(want.iou_pred[i]))}
        record(kind="sample_box", box=i, box_xyxy=boxes[i], **row)
        print(f"box {i}: " + ", ".join(f"{k} {v:.6f}" for k, v in row.items()))


@pytest.mark.parametrize("split", ["gate", "heldout"])
def test_split(models, split):
    if not SPLITS.is_file():
        missing(f"no splits file at {SPLITS}")
    from tt_medsam.data.msd_spleen import DEFAULT_ROOT, load_case
    from tt_medsam.host.preprocess import box_1024_from_mask

    if not DEFAULT_ROOT.is_dir():
        missing(f"no MSD Task09_Spleen at {DEFAULT_ROOT}")
    tt, ref_model = models
    rows = []
    for s in json.loads(SPLITS.read_text())[split]["samples"][:LIMIT]:
        case = load_case(s["case"])
        image, gt = case.image_u8[s["z"]], case.label[s["z"]] > 0
        h, w = gt.shape
        b = box_1024_from_mask(gt)
        box = [float(b[0]) * w / 1024, float(b[1]) * h / 1024, float(b[2]) * w / 1024, float(b[3]) * h / 1024]
        out, want = tt(image, [box]), ref_model(image, [box])
        iou_err = abs(float(out.iou_pred[0]) - float(want.iou_pred[0]))
        rows.append({"mask": dice(out.masks[0], want.masks[0]), "pcc": pcc(out.low_res_logits, want.low_res_logits),
                     "ddsc": abs(dice(gt, out.masks[0]) - dice(gt, want.masks[0])), "iou": iou_err})
        record(kind="slice", split=split, id=s["id"], mask_dice_vs_fp32=rows[-1]["mask"],
               logits_pcc_vs_fp32=rows[-1]["pcc"], abs_delta_dsc=rows[-1]["ddsc"], iou_pred=float(out.iou_pred[0]),
               iou_pred_fp32=float(want.iou_pred[0]), iou_pred_abs_err_vs_fp32=iou_err)
        print(f"{split} {s['id']}: mask Dice {rows[-1]['mask']:.6f}, logits PCC {rows[-1]['pcc']:.6f}, "
              f"|dDSC| {rows[-1]['ddsc']:.6f}, |iou - fp32| {iou_err:.6f}")
    check(f"{split}.mask_dice_vs_fp32_min", float(np.min([r["mask"] for r in rows])))
    check(f"{split}.logits_pcc_vs_fp32_min", float(np.min([r["pcc"] for r in rows])))
    check(f"{split}.mean_abs_delta_dsc", float(np.mean([r["ddsc"] for r in rows])))
    check(f"{split}.iou_pred_abs_err_vs_fp32_max", float(np.max([r["iou"] for r in rows])))
