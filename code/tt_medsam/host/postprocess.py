"""Host postprocessing, matching medsam_inference() in bowang-lab/MedSAM MedSAM_Inference.py."""

import numpy as np
import torch
import torch.nn.functional as F

THRESHOLD = 0.5


def logits_to_mask(low_res_logits: np.ndarray, height: int, width: int) -> np.ndarray:
    """(B, 1, 256, 256) logits -> (B, H, W) uint8: sigmoid, bilinear (align_corners=False) to (H, W), > 0.5.

    Always fp32, whatever precision the backend ran in.
    """
    probs = torch.sigmoid(torch.as_tensor(low_res_logits, dtype=torch.float32))
    probs = F.interpolate(probs, size=(height, width), mode="bilinear", align_corners=False)
    return (probs[:, 0].numpy() > THRESHOLD).astype(np.uint8)
