"""Compare device stage outputs to the phase-1 fp32 goldens (eval/goldens/manifest.json names the stages).

The goldens are local to the port repo (not shipped). MEDSAM_GOLDENS points elsewhere.

Device tensors are token-major (1, N, C); goldens keep the upstream layouts. to_golden_layout maps one onto
the other so every comparison is against the golden file unchanged.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

GOLDENS = Path(os.environ.get("MEDSAM_GOLDENS") or Path(__file__).resolve().parents[3] / "eval" / "goldens")


def load_golden(sample: str, stage: str) -> torch.Tensor:
    return torch.from_numpy(np.load(GOLDENS / sample / f"{stage}.npy"))


def samples() -> list[str]:
    return list(json.loads((GOLDENS / "manifest.json").read_text())["samples"])


NCHW_STAGES = frozenset({"encoder.neck", "prompt.dense", "prompt.image_pe", "decoder.upscaled"})


def to_golden_layout(stage: str, t: torch.Tensor, golden_shape: tuple[int, ...]) -> torch.Tensor:
    """Device (1, N, C) or flat outputs -> the golden's shape. NCHW goldens get a token -> channel transpose."""
    t = t.float()
    if stage in NCHW_STAGES:
        b, c, h, w = golden_shape
        return t.reshape(b, h * w, c).transpose(1, 2).reshape(golden_shape)
    return t.reshape(golden_shape)


@dataclass(frozen=True)
class Agreement:
    pcc: float
    nrmse: float
    max_abs: float

    def passes(self, gate: dict) -> bool:
        return self.pcc >= gate["pcc_min"] and self.nrmse <= gate["nrmse_max"]

    def as_dict(self) -> dict:
        return {"pcc": self.pcc, "nrmse": self.nrmse, "max_abs": self.max_abs}


def agreement(got: torch.Tensor, want: torch.Tensor) -> Agreement:
    """PCC is scale-blind and 0 on constant tensors (tt-metal #59488), so NRMSE (rms error / rms golden) goes with it."""
    g, w = got.double().flatten(), want.double().flatten()
    pcc = torch.corrcoef(torch.stack([g, w]))[0, 1].item()
    nrmse = ((g - w).pow(2).mean().sqrt() / w.pow(2).mean().sqrt()).item()
    return Agreement(pcc, nrmse, (g - w).abs().max().item())
