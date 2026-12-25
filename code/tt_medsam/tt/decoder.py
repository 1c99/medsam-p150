"""SAM mask decoder on TTNN (multimask_output=False, as MedSAM_Inference.py calls it).

Structure follows models/demos/vision/segmentation/sam2/tt/tt_mask_decoder.py from tenstorrent/tt-metal PR #50802
(closed, not merged; eyonce/tt-metal@718b462c) (TtAttention / TtTwoWayAttentionBlock /
TtTwoWayTransformer, Apache-2.0), minus the SAM2-only high-res skips and object-score token. Differences:
- attention is matmul + softmax + matmul: the token side has 7 rows and heads are 16 or 32 wide, so a
  fused SDPA buys nothing here;
- each ConvTranspose2d (kernel 2, stride 2, no overlap) is a linear to 4 * C_out followed by a
  depth-to-space permute, which is the same arithmetic without conv weight preparation;
- only hypernetwork MLP 0 runs, because only mask 0 is returned;
- the IoU head (3 linears on the one IoU token, 0.13 MFLOP) runs on the host in fp32, with the upstream module. On
  the device its fp32 operands are read as TF32, truncated, which biased iou_pred low by about 0.0006 on 35
  diagnosis slices (an fp32 host head on the same device token removed it; measured 2026-12-25).

Layouts: image tokens (1, 4096, 256) raster order; prompt tokens (1, 7, 256) = [iou, 4 mask tokens, 2 box corners].
"""

import copy
from dataclasses import dataclass

import torch
import ttnn

from tt_medsam.tt.common import LayerNorm, Linear, to_device
from tt_medsam.tt.profiles import Precision

GRID = 64


@dataclass(frozen=True)
class Attention:
    q: Linear
    k: Linear
    v: Linear
    out: Linear
    heads: int
    internal: int

    @classmethod
    def from_torch(cls, a, device, wdtype) -> "Attention":
        lin = lambda m: Linear.from_torch(m.weight, m.bias, device, wdtype)
        return cls(lin(a.q_proj), lin(a.k_proj), lin(a.v_proj), lin(a.out_proj), a.num_heads, a.internal_dim)

    def __call__(self, q, k, v, cfg):
        hd = self.internal // self.heads

        def split(t):
            b, n, _ = t.shape
            return ttnn.permute(ttnn.reshape(t, (b, n, self.heads, hd)), (0, 2, 1, 3))

        qh, kh, vh = split(self.q(q, cfg)), split(self.k(k, cfg)), split(self.v(v, cfg))
        scores = ttnn.multiply(ttnn.matmul(qh, kh, transpose_b=True, compute_kernel_config=cfg), hd**-0.5)
        attn = ttnn.softmax(scores, dim=-1, numeric_stable=True, compute_kernel_config=cfg)
        o = ttnn.matmul(attn, vh, compute_kernel_config=cfg)
        b, _, n, _ = o.shape
        return self.out(ttnn.reshape(ttnn.permute(o, (0, 2, 1, 3)), (b, n, self.internal)), cfg)


@dataclass(frozen=True)
class MLP:
    layers: tuple[Linear, ...]

    @classmethod
    def from_torch(cls, layers, device, wdtype) -> "MLP":
        return cls(tuple(Linear.from_torch(l.weight, l.bias, device, wdtype) for l in layers))

    def __call__(self, x, cfg):
        for i, lin in enumerate(self.layers):
            x = lin(x, cfg)
            if i < len(self.layers) - 1:
                x = ttnn.relu(x)
        return x


@dataclass(frozen=True)
class TwoWayBlock:
    self_attn: Attention
    norm1: LayerNorm
    cross_t2i: Attention
    norm2: LayerNorm
    mlp: MLP
    norm3: LayerNorm
    cross_i2t: Attention
    norm4: LayerNorm
    skip_first_layer_pe: bool

    @classmethod
    def from_torch(cls, blk, device, wdtype) -> "TwoWayBlock":
        ln = lambda n: LayerNorm.from_torch(n.weight, n.bias, n.eps, device)
        att = lambda a: Attention.from_torch(a, device, wdtype)
        return cls(att(blk.self_attn), ln(blk.norm1), att(blk.cross_attn_token_to_image), ln(blk.norm2),
                   MLP.from_torch([blk.mlp.lin1, blk.mlp.lin2], device, wdtype), ln(blk.norm3),
                   att(blk.cross_attn_image_to_token), ln(blk.norm4), blk.skip_first_layer_pe)

    def __call__(self, queries, keys, query_pe, key_pe, cfg):
        if self.skip_first_layer_pe:
            queries = self.self_attn(queries, queries, queries, cfg)
        else:
            q = ttnn.add(queries, query_pe)
            queries = ttnn.add(queries, self.self_attn(q, q, queries, cfg))
        queries = self.norm1(queries, cfg)
        k = ttnn.add(keys, key_pe)
        q = ttnn.add(queries, query_pe)
        queries = self.norm2(ttnn.add(queries, self.cross_t2i(q, k, keys, cfg)), cfg)
        queries = self.norm3(ttnn.add(queries, self.mlp(queries, cfg)), cfg)
        q = ttnn.add(queries, query_pe)
        keys = self.norm4(ttnn.add(keys, self.cross_i2t(k, q, queries, cfg)), cfg)
        return queries, keys


@dataclass(frozen=True)
class ConvTranspose2x2:
    """ConvTranspose2d(kernel 2, stride 2) on NHWC tokens: (1, H*W, Cin) -> (1, 2H*2W, Cout)."""

    lin: Linear
    out_channels: int

    @classmethod
    def from_torch(cls, conv, device, wdtype) -> "ConvTranspose2x2":
        cin, cout = conv.weight.shape[:2]
        w = conv.weight.permute(0, 2, 3, 1).reshape(cin, 4 * cout)
        return cls(Linear.from_torch(w.t(), conv.bias.repeat(4), device, wdtype), cout)

    def __call__(self, x, side: int, cfg):
        c = self.out_channels
        y = ttnn.to_layout(self.lin(x, cfg), ttnn.ROW_MAJOR_LAYOUT)
        y = ttnn.reshape(y, (side, side, 2, 2 * c))
        y = ttnn.reshape(ttnn.permute(y, (0, 2, 1, 3)), (1, 4 * side * side, c))
        return ttnn.to_layout(y, ttnn.TILE_LAYOUT)


@dataclass(frozen=True)
class MaskDecoder:
    layers: tuple[TwoWayBlock, ...]
    final_attn: Attention
    norm_final: LayerNorm
    up1: ConvTranspose2x2
    up_norm: LayerNorm
    up2: ConvTranspose2x2
    hyper0: MLP
    iou_head: torch.nn.Module  # host, fp32
    output_tokens: torch.Tensor
    prec: Precision
    device: object

    @classmethod
    def from_torch(cls, md, device, prec: Precision) -> "MaskDecoder":
        w = prec.weights
        t = md.transformer
        up1, ln, _, up2, _ = md.output_upscaling
        return cls(
            tuple(TwoWayBlock.from_torch(b, device, w) for b in t.layers),
            Attention.from_torch(t.final_attn_token_to_image, device, w),
            LayerNorm.from_torch(t.norm_final_attn.weight, t.norm_final_attn.bias, t.norm_final_attn.eps, device),
            ConvTranspose2x2.from_torch(up1, device, w),
            LayerNorm.from_torch(ln.weight, ln.bias, ln.eps, device),
            ConvTranspose2x2.from_torch(up2, device, w),
            MLP.from_torch(md.output_hypernetworks_mlps[0].layers, device, w),
            copy.deepcopy(md.iou_prediction_head).float().eval(),
            torch.cat([md.iou_token.weight, md.mask_tokens.weight], dim=0).detach().float(),
            prec,
            device,
        )

    def upload_tokens(self, sparse: torch.Tensor) -> ttnn.Tensor:
        """sparse (1, 2, 256) from the host prompt encoder -> device tokens (1, 7, 256) in prec.activations."""
        return to_device(torch.cat([self.output_tokens[None], sparse.float()], dim=1), self.device,
                         dtype=self.prec.activations)

    def __call__(self, src, image_pe, tokens, on_stage=None):
        """src = image embedding + dense prompt embedding, (1, 4096, 256), in the encoder's dtype; image_pe
        (1, 4096, 256) and tokens (1, 7, 256) in prec.activations. Returns (low-res logits (1, 1, 65536), IoU token
        (1, 1, 256)), both on device in prec.activations; ``iou`` turns the token into iou_pred."""
        emit = on_stage or (lambda name, t: None)
        cfg = self.prec.kernel_config(self.device)
        if src.dtype != self.prec.activations:
            src = ttnn.typecast(src, self.prec.activations)
        queries, keys = tokens, src
        for layer in self.layers:
            queries, keys = layer(queries, keys, tokens, image_pe, cfg)
        q = ttnn.add(queries, tokens)
        k = ttnn.add(keys, image_pe)
        queries = self.norm_final(ttnn.add(queries, self.final_attn(q, k, keys, cfg)), cfg)
        emit("decoder.transformer.tokens", queries)
        emit("decoder.transformer.image", keys)
        x = self.up1(keys, GRID, cfg)
        x = ttnn.gelu(self.up_norm(x, cfg), fast_and_approximate_mode=False)
        up = ttnn.gelu(self.up2(x, 2 * GRID, cfg), fast_and_approximate_mode=False)
        emit("decoder.upscaled", up)
        hyper = self.hyper0(ttnn.slice(queries, (0, 1, 0), (1, 2, 256)), cfg)
        iou_token = ttnn.slice(queries, (0, 0, 0), (1, 1, 256))
        logits = ttnn.matmul(hyper, up, transpose_b=True, compute_kernel_config=cfg)
        emit("decoder.low_res_logits", logits)
        return logits, iou_token

    @torch.no_grad()
    def iou(self, iou_token, on_stage=None) -> torch.Tensor:
        """IoU token (1, 1, 256) from ``__call__`` -> iou of the 4 masks (1, 4) float32, by the host fp32 head."""
        iou = self.iou_head(ttnn.to_torch(iou_token).float().reshape(1, 256))
        if on_stage:
            on_stage("decoder.iou_head", iou)
        return iou
