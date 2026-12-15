"""make_demo.py --compare: the committed-eval cross-check (with a negative control) and the rendered overlay."""

import importlib.util
import io
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def demo():
    spec = importlib.util.spec_from_file_location("medsam_make_demo", REPO / "code" / "scripts" / "make_demo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def disc(h, w, cy, cx, r):
    yy, xx = np.mgrid[:h, :w]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def case(demo):
    gt = disc(128, 128, 64, 60, 20)
    ref = disc(128, 128, 64, 62, 20)
    tt = ref.copy()
    tt[64, 82] = ~tt[64, 82]
    row = {"id": "s", "dsc": demo.dice(gt, tt), "vs_fp32": {"dsc_ref": demo.dice(gt, ref), "pixels_flipped": 1}}
    return gt, ref, tt, row


def test_check_passes_when_the_masks_reproduce_the_committed_eval_row(demo):
    gt, ref, tt, row = case(demo)
    got = demo.check_against_eval(row, gt, ref, tt)
    assert got["pixels_flipped"] == 1 and got["dsc_tt"] == pytest.approx(row["dsc"])


def test_check_refuses_a_tt_mask_that_does_not_match_the_committed_row(demo):
    gt, ref, tt, row = case(demo)
    tt[10, 10] = True
    with pytest.raises(demo.EvalMismatch, match="dsc"):
        demo.check_against_eval(row, gt, ref, tt)


def test_check_refuses_a_reference_mask_that_does_not_match(demo):
    gt, ref, tt, row = case(demo)
    with pytest.raises(demo.EvalMismatch, match="dsc_ref"):
        demo.check_against_eval(row, gt, ref & ~disc(128, 128, 64, 62, 5), tt)


def test_check_refuses_a_flipped_pixel_count_that_does_not_match_when_both_dice_do(demo):
    gt, ref, tt, row = case(demo)
    row["vs_fp32"]["pixels_flipped"] = 2
    with pytest.raises(demo.EvalMismatch, match="pixels_flipped recomputed 1 != committed 2"):
        demo.check_against_eval(row, gt, ref, tt)


def test_compare_render_is_labelled_ttsim_output_and_small(demo):
    gt, ref, tt, row = case(demo)
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, (512, 512), dtype=np.uint8)
    pad = lambda m: np.pad(m, ((0, 384), (0, 384)))  # noqa: E731
    img = demo.render_compare(image, pad(gt), pad(ref), pad(tt), title="s", stats={"dsc_tt": 0.9, "dsc_ref": 0.91,
                                                                                    "pixels_flipped": 1})
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    assert buf.tell() < 300_000
    assert img.width >= 3 * 256 and img.height > 256
    assert "ttsim output" in demo.caption("s", {"dsc_tt": 0.9, "dsc_ref": 0.91, "pixels_flipped": 1})
