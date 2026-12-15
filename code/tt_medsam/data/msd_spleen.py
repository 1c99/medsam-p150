"""MSD Task09_Spleen loading with the pre_CT_MR.py label filtering (3D dust < 1000 voxels,
then 2D dust < 100 px per slice). Arrays are SimpleITK order (z, y, x), as upstream."""

import os
from dataclasses import dataclass
from pathlib import Path

import cc3d
import numpy as np
import SimpleITK as sitk

from tt_medsam.host.preprocess import window_ct

DEFAULT_ROOT = Path(os.environ.get("MEDSAM_DATA") or Path(__file__).resolve().parents[5] / "data" / "medsam-p150") / "Task09_Spleen"
VOXEL_THRE_3D = 1000
VOXEL_THRE_2D = 100


@dataclass(frozen=True)
class Case:
    case_id: str
    image_u8: np.ndarray  # (Z, H, W) uint8, CT window applied volume-wide
    label: np.ndarray  # (Z, H, W) uint8, filtered
    spacing_yx_mm: tuple[float, float]


def case_ids(root: Path = DEFAULT_ROOT) -> list[str]:
    return sorted(p.name.removesuffix(".nii.gz") for p in (root / "labelsTr").glob("spleen_*.nii.gz"))


def filter_label(label: np.ndarray) -> np.ndarray:
    label = cc3d.dust(np.uint8(label), threshold=VOXEL_THRE_3D, connectivity=26, in_place=False)
    for z in range(label.shape[0]):
        label[z] = cc3d.dust(label[z], threshold=VOXEL_THRE_2D, connectivity=8, in_place=False)
    return label


def load_label(case_id: str, root: Path = DEFAULT_ROOT) -> tuple[np.ndarray, tuple[float, float]]:
    itk = sitk.ReadImage(str(root / "labelsTr" / f"{case_id}.nii.gz"))
    sx, sy, _ = itk.GetSpacing()
    return filter_label(sitk.GetArrayFromImage(itk)), (float(sy), float(sx))


def load_case(case_id: str, root: Path = DEFAULT_ROOT) -> Case:
    label, spacing = load_label(case_id, root)
    hu = sitk.GetArrayFromImage(sitk.ReadImage(str(root / "imagesTr" / f"{case_id}.nii.gz")))
    return Case(case_id, window_ct(hu), label, spacing)
