import numpy as np
import pytest
import torch

from tt_medsam.host.metrics import dice, nsd, pcc
from tt_medsam.host.postprocess import logits_to_mask
from tt_medsam.host.preprocess import (
    BBOX_SHIFT,
    IMAGE_SIZE,
    box_1024_from_mask,
    box_to_1024,
    image_to_input,
    window_ct,
)


def test_window_ct_maps_abdomen_window_to_uint8():
    hu = np.array([-1000, -160, 40, 240, 3000], dtype=np.int16)
    out = window_ct(hu)
    assert out.dtype == np.uint8
    assert out.tolist() == [0, 0, 127, 255, 255]


def test_window_ct_uses_volume_wide_range():
    volume = np.stack([np.full((4, 4), -100), np.full((4, 4), 200)]).astype(np.int16)
    out = window_ct(volume)
    assert out[0].max() == 0 and out[1].min() == 255, "slices share one min/max"


def test_image_to_input_shape_range_and_channels():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(512, 384), dtype=np.uint8)
    x = image_to_input(img)
    assert x.shape == (1, 3, IMAGE_SIZE, IMAGE_SIZE) and x.dtype == np.float32
    assert x.min() == 0.0 and x.max() == pytest.approx(1.0)
    assert np.array_equal(x[0, 0], x[0, 1]) and np.array_equal(x[0, 1], x[0, 2])


def test_image_to_input_constant_image_is_finite():
    x = image_to_input(np.full((64, 64), 7, dtype=np.uint8))
    assert np.isfinite(x).all() and x.max() == 0.0


def test_image_to_input_is_pre_ct_mr_not_medsam_inference():
    """The served input is pre_CT_MR.py's per-slice resize (mode="constant", no uint8 re-quantization), the recipe
    that built MedSAM's training data and every golden here. MedSAM_Inference.py casts the resized image to uint8
    and uses skimage's default mode; that recipe gives a different input."""
    from skimage import transform

    img = np.random.default_rng(1).integers(0, 256, size=(300, 200), dtype=np.uint8)
    img_3c = np.repeat(img[:, :, None], 3, axis=-1)
    pre_ct_mr = transform.resize(img_3c, (1024, 1024), order=3, preserve_range=True, mode="constant", anti_aliasing=True)
    pre_ct_mr = (pre_ct_mr - pre_ct_mr.min()) / np.clip(pre_ct_mr.max() - pre_ct_mr.min(), a_min=1e-8, a_max=None)
    inference = transform.resize(img_3c, (1024, 1024), order=3, preserve_range=True, anti_aliasing=True).astype(np.uint8)
    inference = (inference - inference.min()) / np.clip(inference.max() - inference.min(), a_min=1e-8, a_max=None)
    x = image_to_input(img)[0].transpose(1, 2, 0)
    np.testing.assert_allclose(x, pre_ct_mr, rtol=0, atol=1e-6)
    assert np.abs(x - inference).max() > 1e-3


def _pre_ct_mr_3c(img: np.ndarray) -> np.ndarray:
    """pre_CT_MR.py's per-slice recipe as written upstream: one 3-channel skimage resize, then min-max."""
    from skimage import transform

    img_3c = np.repeat(img[:, :, None], 3, axis=-1) if img.ndim == 2 else img
    r = transform.resize(img_3c, (1024, 1024), order=3, preserve_range=True, mode="constant", anti_aliasing=True)
    r = (r - r.min()) / np.clip(r.max() - r.min(), a_min=1e-8, a_max=None)
    return np.ascontiguousarray(r.transpose(2, 0, 1)[None], dtype=np.float32)


@pytest.mark.parametrize("name", ["spleen_10_z026", "spleen_33_z055"])
def test_image_to_input_on_samples_gives_the_device_the_upstream_bfloat16_input(name):
    """The device uploads bfloat16: bitwise the upstream recipe's. In fp32 (cpu_fp32) at most one ulp differs."""
    from pathlib import Path

    from PIL import Image

    img = np.asarray(Image.open(Path(__file__).resolve().parents[1] / "samples" / f"{name}.png"))
    got, want = image_to_input(img), _pre_ct_mr_3c(img)
    assert torch.equal(torch.from_numpy(got).bfloat16(), torch.from_numpy(want).bfloat16())
    np.testing.assert_array_max_ulp(got, want, maxulp=1)


@pytest.mark.parametrize("shape", [(300, 700), (512, 512, 3), (1500, 1100, 3)])
def test_image_to_input_matches_upstream_recipe_gray_and_rgb(shape):
    """Each channel is resized on its own; the 3-channel resize differs from that by float64 rounding only."""
    img = np.random.default_rng(2).integers(0, 256, size=shape, dtype=np.uint8)
    np.testing.assert_allclose(image_to_input(img), _pre_ct_mr_3c(img), rtol=0, atol=1e-6)


def test_image_to_input_is_faster_than_the_3_channel_resize():
    import time

    img = np.random.default_rng(3).integers(0, 256, size=(512, 512), dtype=np.uint8)

    def best(fn):
        times = []
        for _ in range(3):
            t = time.perf_counter()
            fn(img)
            times.append(time.perf_counter() - t)
        return min(times)

    assert best(image_to_input) < best(_pre_ct_mr_3c) / 2


def test_box_from_mask_scales_to_1024_and_expands():
    gt = np.zeros((512, 512), dtype=np.uint8)
    gt[100:200, 300:350] = 1
    box = box_1024_from_mask(gt)
    assert box.tolist() == [600 - BBOX_SHIFT, 200 - BBOX_SHIFT, 699 + BBOX_SHIFT, 399 + BBOX_SHIFT]


def test_box_from_mask_clips_at_border():
    gt = np.zeros((512, 512), dtype=np.uint8)
    gt[:10, 500:] = 1
    x0, y0, x1, y1 = box_1024_from_mask(gt).tolist()
    assert y0 == 0 and x1 == IMAGE_SIZE


def test_box_from_empty_mask_raises():
    with pytest.raises(ValueError):
        box_1024_from_mask(np.zeros((8, 8), dtype=np.uint8))


def test_box_to_1024_matches_medsam_inference_scaling():
    assert box_to_1024([95, 255, 190, 350], height=512, width=256).tolist() == pytest.approx([380, 510, 760, 700])


def test_logits_to_mask_upsamples_and_thresholds():
    logits = np.full((2, 1, 256, 256), -10.0, dtype=np.float32)
    logits[0, 0, :128] = 10.0
    logits[1, 0] = 0.0
    mask = logits_to_mask(logits, 512, 300)
    assert mask.shape == (2, 512, 300) and mask.dtype == np.uint8
    assert mask[0, :250].all() and not mask[0, 262:].any()
    assert not mask[1].any(), "sigmoid(0) = 0.5 is not > 0.5"


def test_logits_to_mask_accepts_bf16_values_without_changing_postprocess_precision():
    logits = torch.randn(1, 1, 256, 256)
    as_bf16 = logits.to(torch.bfloat16).float().numpy()
    assert logits_to_mask(as_bf16, 64, 64).shape == (1, 64, 64)


def square(shift_rows=0, size=64):
    m = np.zeros((size, size), dtype=np.uint8)
    m[10 + shift_rows:40 + shift_rows, 10:40] = 1
    return m


def test_metrics_identical_masks():
    assert dice(square(), square()) == 1.0
    assert nsd(square(), square(), (1.0, 1.0)) == 1.0


def test_nsd_tolerance_is_in_mm_not_pixels():
    gt, pred = square(), square(shift_rows=2)
    assert nsd(gt, pred, (1.0, 1.0), tolerance_mm=2.0) == 1.0
    coarse = nsd(gt, pred, (2.0, 1.0), tolerance_mm=2.0)
    assert 0.5 < coarse < 0.75, f"top/bottom edges 4 mm apart fail, vertical edges pass: {coarse}"
    assert dice(gt, pred) == pytest.approx(28 / 30)


def test_metrics_disjoint_masks():
    a = np.zeros((64, 64), dtype=np.uint8)
    b = np.zeros_like(a)
    a[:10, :10] = 1
    b[50:, 50:] = 1
    assert dice(a, b) == 0.0 and nsd(a, b, (1.0, 1.0)) == 0.0


def test_pcc():
    x = np.arange(100, dtype=np.float32)
    assert pcc(x, x) == 1.0
    assert pcc(x, 2 * x + 1) == pytest.approx(1.0)
    assert pcc(x, -x) == pytest.approx(-1.0)


def test_requirements_lock_is_installable_and_pins_the_image_torch():
    """A ``+cpu`` torch only exists on the PyTorch index, so the lock must carry that index itself; the pin is
    tt-metal v0.81.0-rc1's torch (2.11.0+cpu), the one the image runs."""
    from pathlib import Path

    lock = Path(__file__).resolve().parents[3] / "requirements.lock"
    if not lock.is_file():
        pytest.skip("requirements.lock is not shipped")
    lines = [ln.strip() for ln in lock.read_text().splitlines()]
    assert "--extra-index-url https://download.pytorch.org/whl/cpu" in lines
    assert "torch==2.11.0+cpu" in lines


@pytest.mark.parametrize("field,bad", [("low_res_logits", "logits"), ("iou_pred", "iou")])
def test_non_finite_backend_output_raises_naming_the_field(field, bad):
    """The served path's NaN guard (the server maps it to 500): a NaN in logits or IoU never becomes a mask."""
    from tt_medsam.api import MedSAM

    class NanBackend:
        name, precision, device_info = "nan", {}, {}

        def encode(self, image_1024):
            return None

        def decode(self, embedding, boxes_1024):
            logits = np.zeros((len(boxes_1024), 1, 256, 256), np.float32)
            iou = np.full(len(boxes_1024), 0.5, np.float32)
            (logits if bad == "logits" else iou).flat[0] = np.nan
            return logits, iou

        def close(self):
            pass

    model = MedSAM(NanBackend(), profile="fast", weights={}, boot_ms=0.0, warmup_ms=None)
    with pytest.raises(FloatingPointError, match=field):
        model(np.full((64, 64), 9, np.uint8), [[8, 8, 56, 56]])
