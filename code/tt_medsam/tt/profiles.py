"""Precision profiles. One table: every dtype and compute-kernel choice the device path makes comes from here.

fast:     encoder weights bfloat8_b, HiFi2, bf16 dest, approximate exp/GELU. Decoder stays bf16 HiFi4 fp32-dest:
          it is 0.4% of the FLOPs (3.6 of 975.6 GFLOP per call) and loses the most precision.
accurate: bf16 weights, HiFi4, fp32 dest accumulation, exact exp/GELU everywhere.
"""

from dataclasses import dataclass

import ttnn


@dataclass(frozen=True)
class Precision:
    weights: ttnn.DataType
    fidelity: ttnn.MathFidelity
    fp32_dest_acc: bool
    approx: bool

    def kernel_config(self, device) -> ttnn.WormholeComputeKernelConfig:
        return ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=self.fidelity,
            math_approx_mode=self.approx,
            fp32_dest_acc_en=self.fp32_dest_acc,
            packer_l1_acc=self.fp32_dest_acc,
        )


@dataclass(frozen=True)
class Profile:
    name: str
    encoder: Precision
    decoder: Precision


_DECODER = Precision(ttnn.bfloat16, ttnn.MathFidelity.HiFi4, fp32_dest_acc=True, approx=False)

PROFILES: dict[str, Profile] = {
    "fast": Profile(
        "fast",
        encoder=Precision(ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2, fp32_dest_acc=False, approx=True),
        decoder=_DECODER,
    ),
    "accurate": Profile(
        "accurate",
        encoder=Precision(ttnn.bfloat16, ttnn.MathFidelity.HiFi4, fp32_dest_acc=True, approx=False),
        decoder=_DECODER,
    ),
}
