"""Host preprocessing, matching bowang-lab/MedSAM @ d71e8a1 (pre_CT_MR.py, MedSAM_Inference.py,
comparisons/SAM/infer_SAM_2D_npz.py), https://github.com/bowang-lab/MedSAM."""

import numpy as np
from skimage import transform

IMAGE_SIZE = 1024
WINDOW_LEVEL = 40
WINDOW_WIDTH = 400
BBOX_SHIFT = 20


def window_ct(hu: np.ndarray, level: float = WINDOW_LEVEL, width: float = WINDOW_WIDTH) -> np.ndarray:
    """pre_CT_MR.py CT branch: clip to the window, min-max over the clipped array, x255, uint8.

    Upstream applies this to a whole volume, so min/max are volume-wide; pass the volume, not a slice.
    """
    lower, upper = level - width / 2, level + width / 2
    clipped = np.clip(hu, lower, upper)
    scaled = (clipped - np.min(clipped)) / (np.max(clipped) - np.min(clipped)) * 255.0
    return np.uint8(scaled)


def image_to_input(image: np.ndarray) -> np.ndarray:
    """(H, W) or (H, W, 3) uint8 -> (1, 3, 1024, 1024) float32 in [0, 1].

    pre_CT_MR.py per-slice path: repeat to 3 channels, bicubic resize with anti-aliasing (mode="constant"),
    per-image min-max to [0, 1]. No pixel mean/std normalization and no letterbox padding. MedSAM_Inference.py differs:
    it casts the resized image to uint8 before the min-max and uses skimage's default mode.

    Each channel is resized as a 2-D image (a grayscale image once). Upstream's single 3-channel resize runs a 3-D
    cubic spline across the channel axis too, which is about 15x slower and differs only by float64 rounding.
    """
    channels = [image] if image.ndim == 2 else [image[..., c] for c in range(image.shape[-1])]
    resized = np.stack([
        transform.resize(c, (IMAGE_SIZE, IMAGE_SIZE), order=3, preserve_range=True, mode="constant", anti_aliasing=True)
        for c in channels
    ])
    resized = (resized - resized.min()) / np.clip(resized.max() - resized.min(), a_min=1e-8, a_max=None)
    return np.ascontiguousarray(np.broadcast_to(resized[None].astype(np.float32), (1, 3, IMAGE_SIZE, IMAGE_SIZE)))


def box_1024_from_mask(gt: np.ndarray, bbox_shift: int = BBOX_SHIFT) -> np.ndarray:
    """GT box prompt, infer_SAM_2D_npz.py protocol: nearest-resize the mask to 1024, tight box,
    expand every side by a fixed bbox_shift px, clip. Returns (4,) float32 xyxy in 1024 space."""
    gt_1024 = transform.resize(
        gt.astype(np.uint8), (IMAGE_SIZE, IMAGE_SIZE), order=0, preserve_range=True, mode="constant", anti_aliasing=False
    )
    ys, xs = np.where(gt_1024 > 0)
    if xs.size == 0:
        raise ValueError("empty mask has no box")
    x_min = max(0, xs.min() - bbox_shift)
    x_max = min(IMAGE_SIZE, xs.max() + bbox_shift)
    y_min = max(0, ys.min() - bbox_shift)
    y_max = min(IMAGE_SIZE, ys.max() + bbox_shift)
    return np.array([x_min, y_min, x_max, y_max], dtype=np.float32)


def box_to_1024(box_xyxy: np.ndarray, height: int, width: int) -> np.ndarray:
    """MedSAM_Inference.py scaling for a user box given in original-image pixels."""
    return (np.asarray(box_xyxy, dtype=np.float64) / np.array([width, height, width, height]) * IMAGE_SIZE).astype(
        np.float32
    )
