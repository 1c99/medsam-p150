"""MedSAM on TTNN: encoder once per image, decoder once per box, prompt encoder and IoU head on host in fp32.

The prompt encoder stays on host because upstream forces fp32 box coordinates (_pe_encoding) and its
sin/cos arguments reach tens of radians, where bf16 has no precision left. It is two (2 x 128) matmuls per box.
"""

import torch
import ttnn

from tt_medsam.reference.model import MedSAMReference
from tt_medsam.tt.common import to_device
from tt_medsam.tt.decoder import MaskDecoder
from tt_medsam.tt.encoder import ImageEncoder
from tt_medsam.tt.profiles import Profile

LOW_RES = 256


def nchw_to_tokens(t: torch.Tensor) -> torch.Tensor:
    """(1, C, H, W) -> (1, H*W, C), raster order."""
    return t.flatten(2).transpose(1, 2).contiguous()


class TtMedSAM:
    def __init__(self, ref: MedSAMReference, device, profile: Profile):
        sam = ref.sam
        self.device = device
        self.profile = profile
        self.prompt_encoder = sam.prompt_encoder
        self.encoder = ImageEncoder.from_torch(sam.image_encoder, device, profile.encoder)
        self.decoder = MaskDecoder.from_torch(sam.mask_decoder, device, profile.decoder)
        with torch.no_grad():
            pe = self.prompt_encoder
            dense = pe.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(1, -1, *pe.image_embedding_size)
            self.dense = to_device(nchw_to_tokens(dense), device)  # summed in the encoder's dtype; the decoder casts
            self.image_pe = to_device(nchw_to_tokens(pe.get_dense_pe()), device, dtype=profile.decoder.activations)

    def encode(self, image: torch.Tensor, on_stage=None) -> ttnn.Tensor:
        """(1, 3, 1024, 1024) in [0, 1] -> image embedding (1, 4096, 256) on device."""
        return self.encoder(image, on_stage)

    def upload_embedding(self, embedding_nchw: torch.Tensor) -> ttnn.Tensor:
        return to_device(nchw_to_tokens(embedding_nchw), self.device)

    @torch.no_grad()
    def sparse_prompt(self, box: torch.Tensor) -> torch.Tensor:
        """box (4,) xyxy in 1024 space -> (1, 2, 256), host fp32, upstream code."""
        sparse, _ = self.prompt_encoder(points=None, boxes=box.reshape(1, 1, 4).float(), masks=None)
        return sparse

    def decode(self, embedding: ttnn.Tensor, boxes: torch.Tensor, on_stage=None) -> tuple[torch.Tensor, torch.Tensor]:
        """boxes (B, 4) -> (low-res logits (B, 1, 256, 256) f32, iou of mask 0 (B, 1) f32). One decoder pass per box
        against the same embedding."""
        src = ttnn.add(embedding, self.dense)
        logits, ious = [], []
        for box in boxes:
            tokens = self.decoder.upload_tokens(self.sparse_prompt(box))
            lo, iou_token = self.decoder(src, self.image_pe, tokens, on_stage)
            logits.append(ttnn.to_torch(lo).float().reshape(1, 1, LOW_RES, LOW_RES))
            ious.append(self.decoder.iou(iou_token, on_stage)[:, :1])
        return torch.cat(logits), torch.cat(ious)

    def __call__(self, image: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(image), boxes)[0]
