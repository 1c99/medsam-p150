"""Precision profiles. One table: every dtype and compute-kernel choice the device path makes comes from here.

``activations`` is the dtype a stage holds its activations in. A stage's inputs enter the device in it, and every op
keeps its input's dtype. The encoder runs bfloat16 activations only.

fast:     encoder bf16 weights, HiFi3, fp32 dest accumulation, exact exp/GELU.
accurate: encoder bf16 weights, HiFi4, fp32 dest accumulation, exact exp/GELU.
decoder (both): fp32 activations, bf16 weights, HiFi4, fp32 dest accumulation, exact exp/GELU. It is 0.4 % of the
          FLOPs (3.6 of 975.6 GFLOP per call). With bf16 activations, rounding in its token-to-image attention gave
          iou_pred an error as large as a bf16 CPU run's own: an independent draw that the v2 bound (1.5 times that
          run's error, plus 0.002) cannot hold on every slice. The matrix engine still reads fp32 operands as TF32
          (truncated), so the IoU head, where that biased iou_pred low, runs on the host in fp32 (decoder.py).

Up to v0.1.0 the fast encoder stored bfloat8_b weights and ran HiFi2 with bf16 dest accumulation and approximate
exp/GELU, and both decoders ran bf16 activations. That fast encoder failed the v2 mask-Dice rows: mostly through the
bf16 accumulation, it put about six times a bf16 CPU run's error into the image embedding. Do not turn those settings
back on for speed without rescoring.
"""

from dataclasses import dataclass

import ttnn


@dataclass(frozen=True)
class Precision:
    weights: ttnn.DataType
    fidelity: ttnn.MathFidelity
    fp32_dest_acc: bool
    approx: bool
    activations: ttnn.DataType = ttnn.bfloat16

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


_DECODER = Precision(ttnn.bfloat16, ttnn.MathFidelity.HiFi4, fp32_dest_acc=True, approx=False, activations=ttnn.float32)

PROFILES: dict[str, Profile] = {
    "fast": Profile(
        "fast",
        encoder=Precision(ttnn.bfloat16, ttnn.MathFidelity.HiFi3, fp32_dest_acc=True, approx=False,
                          activations=ttnn.bfloat16),
        decoder=_DECODER,
    ),
    "accurate": Profile(
        "accurate",
        encoder=Precision(ttnn.bfloat16, ttnn.MathFidelity.HiFi4, fp32_dest_acc=True, approx=False,
                          activations=ttnn.bfloat16),
        decoder=_DECODER,
    ),
}
