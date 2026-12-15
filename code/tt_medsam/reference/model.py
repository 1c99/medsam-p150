"""fp32 CPU reference for MedSAM: upstream bowang-lab segment_anything modules, official checkpoint.

Call path matches MedSAM_Inference.py: image_encoder on a [0, 1] image (Sam.preprocess's
pixel mean/std is NOT applied), prompt_encoder(boxes), mask_decoder(multimask_output=False).
"""

from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch

from tt_medsam.reference.segment_anything.modeling import (
    ImageEncoderViT,
    MaskDecoder,
    PromptEncoder,
    Sam,
    TwoWayTransformer,
)
from tt_medsam.reference.bf16 import Bf16Rounding, round_bf16, round_module_params
from tt_medsam.weights import MEDSAM_VIT_B, resolve, verify

IMAGE_SIZE = 1024
EMBED_SIZE = 64
LOW_RES = 256
GLOBAL_ATTN_INDEXES = (2, 5, 8, 11)


def build_medsam_vit_b() -> Sam:
    """Same hyperparameters as upstream build_sam_vit_b, minus its interactive download."""
    sam = Sam(
        image_encoder=ImageEncoderViT(
            depth=12,
            embed_dim=768,
            img_size=IMAGE_SIZE,
            mlp_ratio=4,
            norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
            num_heads=12,
            patch_size=16,
            qkv_bias=True,
            use_rel_pos=True,
            global_attn_indexes=list(GLOBAL_ATTN_INDEXES),
            window_size=14,
            out_chans=256,
        ),
        prompt_encoder=PromptEncoder(
            embed_dim=256,
            image_embedding_size=(EMBED_SIZE, EMBED_SIZE),
            input_image_size=(IMAGE_SIZE, IMAGE_SIZE),
            mask_in_chans=16,
        ),
        mask_decoder=MaskDecoder(
            num_multimask_outputs=3,
            transformer=TwoWayTransformer(depth=2, embedding_dim=256, mlp_dim=2048, num_heads=8),
            transformer_dim=256,
            iou_head_depth=3,
            iou_head_hidden_dim=256,
        ),
        pixel_mean=[123.675, 116.28, 103.53],
        pixel_std=[58.395, 57.12, 57.375],
    )
    return sam.eval()


@dataclass(frozen=True)
class Stage:
    """A named tensor captured from one module. kind: "out", "out0"/"out1" (tuple element), or "in"."""

    name: str
    module: str
    kind: str = "out"


STAGES: tuple[Stage, ...] = (
    Stage("encoder.patch_embed", "image_encoder.patch_embed"),
    Stage("encoder.block00.in", "image_encoder.blocks.0", "in"),
    *(Stage(f"encoder.block{i:02d}.attn", f"image_encoder.blocks.{i}.attn") for i in (0, 2)),
    *(Stage(f"encoder.block{i:02d}", f"image_encoder.blocks.{i}") for i in range(12)),
    Stage("encoder.neck", "image_encoder.neck"),
    Stage("prompt.sparse", "prompt_encoder", "out0"),
    Stage("prompt.dense", "prompt_encoder", "out1"),
    Stage("decoder.transformer.tokens", "mask_decoder.transformer", "out0"),
    Stage("decoder.transformer.image", "mask_decoder.transformer", "out1"),
    Stage("decoder.upscaled", "mask_decoder.output_upscaling"),
    Stage("decoder.iou_head", "mask_decoder.iou_prediction_head"),
    Stage("decoder.low_res_logits", "mask_decoder", "out0"),
)


PRECISIONS = ("fp32", "bf16", "bf16_emulated")


class MedSAMReference:
    """precision: "fp32" (the golden), "bf16" (native torch bf16, slow on CPU), or "bf16_emulated"
    (fp32 math, every op result rounded to bf16; see bf16.py). The prompt encoder stays fp32 in all
    three because upstream _pe_encoding casts coords to fp32."""

    def __init__(self, checkpoint: Path | None = None, precision: str = "fp32"):
        assert precision in PRECISIONS, precision
        path = verify(Path(checkpoint)) if checkpoint else resolve(MEDSAM_VIT_B)
        sam = build_medsam_vit_b()
        sam.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        self.dtype = torch.bfloat16 if precision == "bf16" else torch.float32
        self.sam = sam.to(self.dtype)
        self.sam.prompt_encoder.float()
        if precision == "bf16_emulated":
            round_module_params(self.sam.image_encoder)
            round_module_params(self.sam.mask_decoder)
        self.precision = precision
        self.checkpoint = path

    def _numerics(self):
        return Bf16Rounding() if self.precision == "bf16_emulated" else nullcontext()

    def _cast(self, t: torch.Tensor) -> torch.Tensor:
        t = t.to(self.dtype)
        return round_bf16(t) if self.precision == "bf16_emulated" else t

    @torch.inference_mode()
    def encode(self, image_1024: torch.Tensor) -> torch.Tensor:
        """image_1024: (1, 3, 1024, 1024) in [0, 1] -> image embedding (1, 256, 64, 64)."""
        with self._numerics():
            return self.sam.image_encoder(self._cast(image_1024))

    @torch.inference_mode()
    def decode(self, embedding: torch.Tensor, boxes_1024: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """boxes_1024: (B, 4) xyxy in 1024 space -> (low-res logits (B, 1, 256, 256), iou (B, 1))."""
        sparse, dense = self.sam.prompt_encoder(points=None, boxes=boxes_1024[:, None, :].float(), masks=None)
        image_pe = self.sam.prompt_encoder.get_dense_pe()
        with self._numerics():
            return self.sam.mask_decoder(
                image_embeddings=embedding,
                image_pe=self._cast(image_pe),
                sparse_prompt_embeddings=self._cast(sparse),
                dense_prompt_embeddings=self._cast(dense),
                multimask_output=False,
            )

    def __call__(self, image_1024: torch.Tensor, boxes_1024: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(image_1024), boxes_1024)[0]

    def run_with_intermediates(self, image_1024: torch.Tensor, boxes_1024: torch.Tensor) -> dict[str, torch.Tensor]:
        """Every STAGES tensor plus the inputs and image_pe, in execution order."""
        captured: dict[str, torch.Tensor] = {
            "input.image": self._cast(image_1024),
            "input.boxes": boxes_1024.float(),
        }
        modules = dict(self.sam.named_modules())
        handles = []
        for stage in STAGES:
            mod = modules[stage.module]
            if stage.kind == "in":
                hook = lambda m, args, s=stage: captured.__setitem__(s.name, args[0].detach().clone())
                handles.append(mod.register_forward_pre_hook(hook))
            else:
                idx = None if stage.kind == "out" else int(stage.kind[-1])
                hook = lambda m, args, out, s=stage, i=idx: captured.__setitem__(
                    s.name, (out if i is None else out[i]).detach().clone()
                )
                handles.append(mod.register_forward_hook(hook))
        try:
            self(image_1024, boxes_1024)
        finally:
            for h in handles:
                h.remove()
        captured["prompt.image_pe"] = self.sam.prompt_encoder.get_dense_pe().detach().clone()
        missing = [s.name for s in STAGES if s.name not in captured]
        assert not missing, f"stages never ran: {missing}"
        return captured
