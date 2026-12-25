"""Device open and weight upload shared by the encoder and decoder."""

import os
from dataclasses import dataclass

import torch
import ttnn

L1_SMALL_SIZE = 32768
DISPATCH_ENV = "MEDSAM_DISPATCH"
DISPATCH_MODES = ("auto", "eth", "worker")


def dispatch_mode() -> str:
    """MEDSAM_DISPATCH resolved to ``eth`` or ``worker``. Unset or ``auto`` is ``worker``: stock tt-metal 18b718f8
    does not open a p150 with Ethernet dispatch, and the p150a runs use worker dispatch (11 x 10 grid).
    ``eth`` forces the 12 x 10 grid that every recorded ttsim model run used, except the worker check in
    eval/sim/logs/fix1027_j2_worker.log. The port uses interleaved DRAM tensors and default program configs, so both
    grids run the same program."""
    mode = (os.environ.get(DISPATCH_ENV) or "auto").strip().lower()
    if mode not in DISPATCH_MODES:
        raise ValueError(f"{DISPATCH_ENV}={mode!r} is not one of {DISPATCH_MODES}")
    return "worker" if mode == "auto" else mode


def open_device(device_id: int = 0, trace_region_size: int | None = None):
    """One chip with the MEDSAM_DISPATCH dispatch core type. l1_small_size is required by conv2d. trace_region_size
    (bytes) only for the speed table's traced runs (tt/trace.py); None keeps ttnn's default."""
    kind = ttnn.DispatchCoreType.ETH if dispatch_mode() == "eth" else ttnn.DispatchCoreType.WORKER
    extra = {} if trace_region_size is None else {"trace_region_size": trace_region_size}
    return ttnn.open_device(
        device_id=device_id,
        l1_small_size=L1_SMALL_SIZE,
        dispatch_core_config=ttnn.DispatchCoreConfig(kind),
        **extra,
    )


def to_device(t: torch.Tensor, device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT) -> ttnn.Tensor:
    return ttnn.from_torch(t.detach().float().contiguous(), dtype=dtype, layout=layout, device=device)


@dataclass(frozen=True)
class Linear:
    """y = x @ w + b with w stored (in, out) on device. y keeps x's dtype."""

    w: ttnn.Tensor
    b: ttnn.Tensor | None

    @classmethod
    def from_torch(cls, weight: torch.Tensor, bias: torch.Tensor | None, device, dtype) -> "Linear":
        """weight: torch (out, in) layout, as nn.Linear stores it."""
        b = None if bias is None else to_device(bias.reshape(1, -1), device, dtype=ttnn.bfloat16)
        return cls(to_device(weight.t(), device, dtype=dtype), b)

    def __call__(self, x: ttnn.Tensor, kernel_config) -> ttnn.Tensor:
        return ttnn.linear(x, self.w, bias=self.b, compute_kernel_config=kernel_config, dtype=x.dtype)


@dataclass(frozen=True)
class LayerNorm:
    weight: ttnn.Tensor
    bias: ttnn.Tensor
    eps: float

    @classmethod
    def from_torch(cls, weight: torch.Tensor, bias: torch.Tensor, eps: float, device) -> "LayerNorm":
        def rm(t):
            return to_device(t.reshape(1, 1, -1, 32), device, layout=ttnn.ROW_MAJOR_LAYOUT)

        return cls(rm(weight), rm(bias), eps)

    def __call__(self, x: ttnn.Tensor, kernel_config) -> ttnn.Tensor:
        return ttnn.layer_norm(x, weight=self.weight, bias=self.bias, epsilon=self.eps, compute_kernel_config=kernel_config)
