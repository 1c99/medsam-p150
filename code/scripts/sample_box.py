"""The shipped sample slice and its box prompt, taken from the shipped mask (speed_table.py, bench.py)."""

from pathlib import Path

SAMPLES = Path(__file__).resolve().parents[1] / "tt_medsam" / "samples"
NAME = "spleen_10_z026"


def sample() -> tuple[dict, Path]:
    """({"input", "height", "width", "box_xyxy"}, image path); the box is box_1024_from_mask in image pixels."""
    from tt_medsam.api import load_image
    from tt_medsam.host.preprocess import box_1024_from_mask

    gt = load_image(SAMPLES / f"{NAME}.gt.png") > 0
    h, w = gt.shape
    b = box_1024_from_mask(gt)
    box = [float(b[0]) * w / 1024, float(b[1]) * h / 1024, float(b[2]) * w / 1024, float(b[3]) * h / 1024]
    return {"input": f"{NAME}.png", "height": h, "width": w, "box_xyxy": box}, SAMPLES / f"{NAME}.png"
