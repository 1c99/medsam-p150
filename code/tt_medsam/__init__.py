# SPDX-License-Identifier: Apache-2.0
"""MedSAM (SAM ViT-B, box prompt) on one Tenstorrent Blackhole p150 through TTNN, with an fp32 CPU reference backend.

    from tt_medsam import MedSAM
    with MedSAM.from_pretrained() as model:
        out = model("slice.png", [[77, 186, 140.5, 292.5]])
"""

__version__ = "0.1.0"
PACKAGE_REPO = "1c99/medsam-p150"
__all__ = ["MedSAM", "Segmentation", "PACKAGE_REPO", "__version__"]


def __getattr__(name):
    if name in ("MedSAM", "Segmentation"):
        from tt_medsam import api

        return getattr(api, name)
    raise AttributeError(name)
