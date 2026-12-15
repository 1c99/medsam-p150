#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Render media/ from the shipped sample: the CT slice with the box prompt and the predicted mask overlaid.

    python code/scripts/make_demo.py --backend cpu_fp32                       # runs the Python API
    python code/scripts/make_demo.py --from-json examples/output/quickstart.json   # renders a saved quickstart output

    python code/scripts/make_demo.py --compare spleen_13_z028 spleen_20_z071        # fp32 vs tt fast, saved eval logits

--from-json takes the JSON examples/quickstart.py writes (any backend, including a tt run on ttsim), so a slow device
run is rendered without running it again. --compare renders held-out slices from the logits eval.py saved (data dir
runs/cpu_fp32 and runs/tt_fast; the tt ones ran on ttsim). The data dir is $MEDSAM_DATA (holding Task09_Spleen/ and
runs/); unset, it is ../../data/medsam-p150 from the repo root, which only exists for a checkout at ports/medsam-p150,
so set MEDSAM_DATA anywhere else. It draws the GT outline, fp32 CPU mask, tt fast mask and the pixels where they
differ. It first recomputes Dice vs GT for both masks and the flipped-pixel count and refuses to render unless
they equal the committed eval/results_fast_tt*.json row, so the picture is the run the card reports. Each render gets
one row in media/ATTRIBUTION.md: source, licence, changes, size, and what made the mask.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[2]
SAMPLES = REPO / "code" / "tt_medsam" / "samples"
MEDIA = REPO / "media"
HEADER = """# Media attribution

Every file in `media/` is a render made by `code/scripts/make_demo.py` from a sample shipped in
`code/tt_medsam/samples/` or, for the `compare_*.png` files, from a slice of the same dataset's training volumes
(Medical Segmentation Decathlon Task09_Spleen, Memorial Sloan Kettering Cancer Center, CC-BY-SA 4.0; Antonelli et al.,
Nature Communications 13, 4128, 2022). The renders are derivatives of that data and carry the same licence,
CC-BY-SA 4.0.

| file | source | licence | changes | size | mask made by |
| --- | --- | --- | --- | --- | --- |
"""


def render(image: np.ndarray, mask: np.ndarray, box) -> Image.Image:
    base = Image.fromarray(image if image.ndim == 3 else np.stack([image] * 3, -1)).convert("RGB")
    rgb = np.asarray(base).astype(np.float32)
    m = mask.astype(bool)
    rgb[m] = 0.55 * rgb[m] + 0.45 * np.array([255, 60, 40], np.float32)
    edge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
    rgb[edge] = [255, 60, 40]
    out = Image.fromarray(rgb.clip(0, 255).astype(np.uint8))
    ImageDraw.Draw(out).rectangle([float(v) for v in box], outline=(60, 220, 90), width=2)
    return out


class EvalMismatch(RuntimeError):
    """The saved logits do not reproduce the committed eval row."""


def dice(gt: np.ndarray, pred: np.ndarray) -> float:
    from tt_medsam.host.metrics import dice as _dice

    return _dice(gt, pred)


def check_against_eval(row: dict, gt: np.ndarray, ref: np.ndarray, tt: np.ndarray) -> dict:
    """Recompute the row's dsc (tt vs GT), vs_fp32.dsc_ref (fp32 vs GT) and vs_fp32.pixels_flipped from the masks."""
    got = {"dsc_tt": dice(gt, tt), "dsc_ref": dice(gt, ref), "pixels_flipped": int((ref != tt).sum())}
    want = {"dsc_tt": row["dsc"], "dsc_ref": row["vs_fp32"]["dsc_ref"], "pixels_flipped": row["vs_fp32"]["pixels_flipped"]}
    for k in ("dsc_ref", "dsc_tt", "pixels_flipped"):
        if abs(got[k] - want[k]) > 1e-9:
            raise EvalMismatch(f"{row['id']}: {k.replace('dsc_tt', 'dsc')} recomputed {got[k]} != committed {want[k]}")
    return got


GT_RGB, REF_RGB, TT_RGB, DIFF_RGB = (60, 220, 90), (70, 150, 255), (255, 60, 40), (255, 225, 0)
PANEL = 300


def caption(sample: str, st: dict) -> str:
    return (f"{sample}  Dice vs GT: fp32 {st['dsc_ref']:.4f}, tt fast {st['dsc_tt']:.4f}  "
            f"{st['pixels_flipped']} px differ.  tt mask: ttsim output (simulator, not a p150)")


def _edge(m: np.ndarray) -> np.ndarray:
    return m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))


def _crop_box(masks, h, w, margin=24, least=96):
    ys, xs = np.nonzero(np.logical_or.reduce(masks))
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    side = max(least, int(max(ys.max() - ys.min(), xs.max() - xs.min())) + 2 * margin)
    y0 = int(np.clip(cy - side // 2, 0, max(0, h - side)))
    x0 = int(np.clip(cx - side // 2, 0, max(0, w - side)))
    return y0, x0, min(side, h, w)


def _panel(image, gt, fill, rgb, label, font) -> Image.Image:
    from PIL import Image as I

    up = lambda m: np.asarray(I.fromarray(m.astype(np.uint8) * 255).resize((PANEL, PANEL), I.NEAREST)) > 0  # noqa: E731
    base = np.asarray(I.fromarray(image).resize((PANEL, PANEL), I.BILINEAR).convert("RGB")).astype(np.float32)
    f = up(fill)
    base[f] = 0.5 * base[f] + 0.5 * np.array(rgb, np.float32)
    base[_edge(f)] = rgb
    base[_edge(up(gt))] = GT_RGB
    out = I.new("RGB", (PANEL, PANEL + 22), (16, 16, 16))
    out.paste(I.fromarray(base.clip(0, 255).astype(np.uint8)), (0, 22))
    ImageDraw.Draw(out).text((6, 4), label, fill=(235, 235, 235), font=font)
    return out


def render_compare(image, gt, ref, tt, *, title: str, stats: dict) -> Image.Image:
    from PIL import ImageFont

    font = ImageFont.load_default(size=13)
    y0, x0, side = _crop_box([gt, ref, tt], *gt.shape)
    c = lambda a: a[y0:y0 + side, x0:x0 + side]  # noqa: E731
    panels = [_panel(c(image), c(gt), c(ref), REF_RGB, "fp32 CPU reference", font),
              _panel(c(image), c(gt), c(tt), TT_RGB, "tt fast (ttsim output)", font),
              _panel(c(image), c(gt), c(ref != tt), DIFF_RGB, "pixels where they differ", font)]
    out = Image.new("RGB", (3 * PANEL + 8, PANEL + 22 + 40), (16, 16, 16))
    for i, p in enumerate(panels):
        out.paste(p, (i * (PANEL + 4), 0))
    d = ImageDraw.Draw(out)
    d.text((6, PANEL + 26), caption(title, stats), fill=(235, 235, 235), font=font)
    d.text((6, PANEL + 44), "green: ground-truth outline (MSD Spleen, CC-BY-SA 4.0); crop of the 512 x 512 slice",
           fill=(170, 170, 170), font=font)
    return out


def update_attribution(name: str, row: str) -> None:
    path = MEDIA / "ATTRIBUTION.md"
    text = path.read_text() if path.is_file() else HEADER
    lines = [ln for ln in text.splitlines() if not ln.startswith(f"| `{name}` |")]
    path.write_text("\n".join(lines) + "\n" + row + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", default=str(SAMPLES / "spleen_10_z026.reference.json"))
    ap.add_argument("--backend", choices=["tt", "cpu_fp32"])
    ap.add_argument("--profile", choices=["fast", "accurate"])
    ap.add_argument("--from-json", help="a quickstart.json to render instead of running the model")
    ap.add_argument("--simulator", default="", help="for --from-json of a ttsim run: the simulator, e.g. 'ttsim v1.12.1'")
    ap.add_argument("--name", help="output file name in media/ (default: demo_<backend>[_<profile>].png)")
    ap.add_argument("--compare", nargs="+", metavar="ID", help="held-out slice ids with a committed tt fast eval row")
    a = ap.parse_args()
    if a.compare:
        return compare(a.compare)
    ref = json.loads(Path(a.reference).read_text())
    image_path = Path(a.reference).parent / ref["input"]
    image = np.asarray(Image.open(image_path))
    from tt_medsam.api import rle_decode

    if a.from_json:
        q = json.loads(Path(a.from_json).read_text())
        backend, profile = q["backend"], q["profile"]
        m = q["output"]["masks"][0]
        mask, box = rle_decode(m["mask_rle"]), m["box_xyxy"]
    else:
        from tt_medsam import MedSAM

        with MedSAM.from_pretrained(backend=a.backend, profile=a.profile, warmup=False) as model:
            out = model(image_path, [ref["box_xyxy"]])
            backend, profile = model.backend, model.profile
        mask, box = out.masks[0], ref["box_xyxy"]
    made_by = backend + ("" if backend == "cpu_fp32" else f", profile {profile}") + (f", {a.simulator}" if a.simulator else "")
    name = a.name or f"demo_{backend}" + ("" if backend == "cpu_fp32" else f"_{profile}") + ".png"
    MEDIA.mkdir(exist_ok=True)
    render(image, mask, box).save(MEDIA / name, optimize=True)
    size = (MEDIA / name).stat().st_size
    update_attribution(name, f"| `{name}` | `code/tt_medsam/samples/{ref['input']}` | CC-BY-SA 4.0 | predicted mask "
                             f"(red) and box prompt (green) drawn over the slice | {size} bytes | {made_by} |")
    print(f"wrote media/{name} ({size} bytes), mask by {made_by}")
    return 0


def committed_row(sample_id: str) -> tuple[dict, str]:
    for path in sorted((REPO / "eval").glob("results_fast_tt*.json")):
        for split in json.loads(path.read_text())["splits"].values():
            for row in split["samples"]:
                if row["id"] == sample_id:
                    return row, path.relative_to(REPO).as_posix()
    raise SystemExit(f"{sample_id}: no row in eval/results_fast_tt*.json")


def compare(ids: list[str]) -> int:
    import hashlib

    from tt_medsam.data.msd_spleen import DEFAULT_ROOT, load_case
    from tt_medsam.host.postprocess import logits_to_mask

    runs = DEFAULT_ROOT.parent / "runs"
    MEDIA.mkdir(exist_ok=True)
    for sample_id in ids:
        row, source = committed_row(sample_id)
        case_id, z = sample_id.rsplit("_z", 1)
        case = load_case(case_id)
        image, gt = case.image_u8[int(z)], case.label[int(z)] > 0
        h, w = gt.shape
        logits = {b: runs / b / f"{sample_id}.npy" for b in ("cpu_fp32", "tt_fast")}
        ref, tt = (logits_to_mask(np.load(logits[b]), h, w)[0].astype(bool) for b in ("cpu_fp32", "tt_fast"))
        st = check_against_eval(row, gt, ref, tt)
        name = f"compare_{sample_id}.png"
        render_compare(image, gt, ref, tt, title=sample_id, stats=st).save(MEDIA / name, optimize=True)
        size = (MEDIA / name).stat().st_size
        sha = {b: hashlib.sha256(p.read_bytes()).hexdigest()[:12] for b, p in logits.items()}
        update_attribution(name, f"| `{name}` | MSD Task09_Spleen `imagesTr/{case_id}.nii.gz` and `labelsTr`, slice z={int(z)} "
                                 f"(CT window as eval.py) | CC-BY-SA 4.0 | cropped; GT outline (green), fp32 mask (blue), "
                                 f"tt mask (red), differing pixels (yellow), caption | {size} bytes | fp32 CPU reference and "
                                 f"tt profile fast on ttsim v1.12.1 (ttsim output, not a p150): eval.py logits "
                                 f"cpu_fp32 {sha['cpu_fp32']}, tt_fast {sha['tt_fast']}; Dice and px match `{source}` |")
        print(f"wrote media/{name} ({size} bytes): {caption(sample_id, st)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
