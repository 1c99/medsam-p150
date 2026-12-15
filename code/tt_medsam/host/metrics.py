"""DSC and NSD for 2D masks via DeepMind surface-distance (the library upstream utils/SurfaceDice.py
is derived from; upstream's copy is 3D-only and uses APIs removed in numpy 2)."""

import numpy as np
import surface_distance as sd

NSD_TOLERANCE_MM = 2.0


def dice(gt: np.ndarray, pred: np.ndarray) -> float:
    return float(sd.compute_dice_coefficient(gt.astype(bool), pred.astype(bool)))


def nsd(gt: np.ndarray, pred: np.ndarray, spacing_mm: tuple[float, float], tolerance_mm: float = NSD_TOLERANCE_MM) -> float:
    """Normalized surface Dice. spacing_mm is (row, col) for the 2D array, in mm."""
    distances = sd.compute_surface_distances(gt.astype(bool), pred.astype(bool), tuple(float(s) for s in spacing_mm))
    return float(sd.compute_surface_dice_at_tolerance(distances, tolerance_mm))


def pcc(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation of two flattened tensors, computed in float64 (tt-metal comp_pcc convention)."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if np.array_equal(a, b):
        return 1.0
    return float(np.corrcoef(a, b)[0, 1])
