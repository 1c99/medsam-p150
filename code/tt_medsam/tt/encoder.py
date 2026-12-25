"""SAM ViT-B image encoder on TTNN: patch embed, 12 blocks (8 windowed 14x14, 4 global), neck.

Token layout on device: (B, N, C) TILE, rows in raster order h * W + w, so (1, 4096, 768) for the
residual stream. Window blocks partition after norm1 into (25, 196, 768) and undo it before the residual
add, as upstream does (padded tokens are zeros after norm1 and take part in attention unmasked).

Attention uses the rel-pos-as-augmented-SDPA rewrite of reference/relpos_sdpa.py: q' = [q * scale, q.Rh^T,
q.Rw^T], k' = [k, onehot(kh), onehot(kw)], v' = [v, 0], one fused SDPA with scale 1, then the first 64
output columns. The H and W rel-pos blocks are zero-padded to a multiple of 32 columns (window: 14 -> 32)
so every concat is tile aligned.
"""

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
import ttnn

from tt_medsam.reference.segment_anything.modeling.image_encoder import ImageEncoderViT, get_rel_pos
from tt_medsam.tt.common import LayerNorm, Linear, to_device
from tt_medsam.tt.profiles import Precision

GRID = 64
PATCH = 16
DIM = 768
HEADS = 12
HEAD_DIM = DIM // HEADS
WINDOW = 14
PADDED_GRID = 70
WINDOWS_PER_SIDE = PADDED_GRID // WINDOW


def _round32(n: int) -> int:
    return (n + 31) // 32 * 32


@dataclass(frozen=True)
class AttentionGeometry:
    """batch: windows (25) or 1; side: tokens per side of one attention group (14 or 64)."""

    batch: int
    side: int

    @property
    def tokens(self) -> int:
        return self.side * self.side

    @property
    def rel_cols(self) -> int:
        return _round32(self.side)


WINDOWED = AttentionGeometry(batch=WINDOWS_PER_SIDE**2, side=WINDOW)
GLOBAL = AttentionGeometry(batch=1, side=GRID)


@dataclass(frozen=True)
class AttentionConstants:
    """Device constants shared by every block with the same geometry."""

    onehot_k: ttnn.Tensor
    zeros_v: ttnn.Tensor

    @classmethod
    def build(cls, g: AttentionGeometry, device) -> "AttentionConstants":
        idx = torch.arange(g.tokens)
        oh = torch.cat([F.one_hot(idx // g.side, g.rel_cols), F.one_hot(idx % g.side, g.rel_cols)], dim=-1).float()
        oh = oh.expand(g.batch, HEADS, g.tokens, 2 * g.rel_cols)
        return cls(to_device(oh, device), to_device(torch.zeros_like(oh), device))


@dataclass(frozen=True)
class Attention:
    q: Linear
    k: Linear
    v: Linear
    proj: Linear
    rel_h: ttnn.Tensor
    rel_w: ttnn.Tensor
    geometry: AttentionGeometry

    @classmethod
    def from_torch(cls, attn, g: AttentionGeometry, device, wdtype) -> "Attention":
        wq, wk, wv = attn.qkv.weight.chunk(3)
        bq, bk, bv = attn.qkv.bias.chunk(3)

        def table(rel_pos):
            r = get_rel_pos(g.side, g.side, rel_pos).permute(0, 2, 1)
            return to_device(F.pad(r, (0, g.rel_cols - g.side)), device)

        return cls(
            Linear.from_torch(wq, bq, device, wdtype),
            Linear.from_torch(wk, bk, device, wdtype),
            Linear.from_torch(wv, bv, device, wdtype),
            Linear.from_torch(attn.proj.weight, attn.proj.bias, device, wdtype),
            table(attn.rel_pos_h),
            table(attn.rel_pos_w),
            g,
        )

    def __call__(self, x, consts: AttentionConstants, prec: Precision, device):
        g = self.geometry
        cfg = prec.kernel_config(device)
        bh, s, n = g.batch * HEADS, g.side, g.tokens

        def heads(t):
            return ttnn.permute(ttnn.reshape(t, (g.batch, n, HEADS, HEAD_DIM)), (0, 2, 1, 3))

        q, k, v = (heads(lin(x, cfg)) for lin in (self.q, self.k, self.v))
        grid = ttnn.reshape(q, (bh, s, s, HEAD_DIM))
        by_row = ttnn.reshape(ttnn.permute(grid, (1, 0, 2, 3)), (s, bh * s, HEAD_DIM))
        rel_h = ttnn.matmul(by_row, self.rel_h, compute_kernel_config=cfg)
        rel_h = ttnn.permute(ttnn.reshape(rel_h, (s, bh, s, g.rel_cols)), (1, 0, 2, 3))
        by_col = ttnn.reshape(ttnn.permute(grid, (2, 0, 1, 3)), (s, bh * s, HEAD_DIM))
        rel_w = ttnn.matmul(by_col, self.rel_w, compute_kernel_config=cfg)
        rel_w = ttnn.permute(ttnn.reshape(rel_w, (s, bh, s, g.rel_cols)), (1, 2, 0, 3))
        shape = (g.batch, HEADS, n, g.rel_cols)
        q_aug = ttnn.concat(
            [ttnn.multiply(q, HEAD_DIM**-0.5), ttnn.reshape(rel_h, shape), ttnn.reshape(rel_w, shape)], dim=-1
        )
        k_aug = ttnn.concat([k, consts.onehot_k], dim=-1)
        v_aug = ttnn.concat([v, consts.zeros_v], dim=-1)
        program = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
            q_chunk_size=64,
            k_chunk_size=64 if g is WINDOWED else 128,
            exp_approx_mode=prec.approx,
        )
        out = ttnn.transformer.scaled_dot_product_attention(
            q_aug, k_aug, v_aug, is_causal=False, scale=1.0, program_config=program, compute_kernel_config=cfg
        )
        out = ttnn.slice(out, (0, 0, 0, 0), (g.batch, HEADS, n, HEAD_DIM))
        out = ttnn.reshape(ttnn.permute(out, (0, 2, 1, 3)), (g.batch, n, DIM))
        return self.proj(out, cfg)


def window_partition(x):
    """(1, 4096, 768) TILE -> (25, 196, 768) TILE, zero-padding the 64x64 grid to 70x70."""
    x = ttnn.reshape(ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT), (1, GRID, GRID, DIM))
    pad = PADDED_GRID - GRID
    x = ttnn.pad(x, [(0, 0), (0, pad), (0, pad), (0, 0)], 0.0)
    x = ttnn.reshape(x, (WINDOWS_PER_SIDE, WINDOW, WINDOWS_PER_SIDE, WINDOW * DIM))
    x = ttnn.reshape(ttnn.permute(x, (0, 2, 1, 3)), (WINDOWED.batch, WINDOWED.tokens, DIM))
    return ttnn.to_layout(x, ttnn.TILE_LAYOUT)


def window_unpartition(x):
    """(25, 196, 768) TILE -> (1, 4096, 768) TILE."""
    x = ttnn.reshape(ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT), (WINDOWS_PER_SIDE, WINDOWS_PER_SIDE, WINDOW, WINDOW * DIM))
    x = ttnn.reshape(ttnn.permute(x, (0, 2, 1, 3)), (1, PADDED_GRID, PADDED_GRID, DIM))
    x = ttnn.slice(x, (0, 0, 0, 0), (1, GRID, GRID, DIM))
    return ttnn.to_layout(ttnn.reshape(x, (1, GRID * GRID, DIM)), ttnn.TILE_LAYOUT)


@dataclass(frozen=True)
class Block:
    norm1: LayerNorm
    attn: Attention
    norm2: LayerNorm
    fc1: Linear
    fc2: Linear

    @classmethod
    def from_torch(cls, blk, device, wdtype) -> "Block":
        g = WINDOWED if blk.window_size > 0 else GLOBAL
        return cls(
            LayerNorm.from_torch(blk.norm1.weight, blk.norm1.bias, blk.norm1.eps, device),
            Attention.from_torch(blk.attn, g, device, wdtype),
            LayerNorm.from_torch(blk.norm2.weight, blk.norm2.bias, blk.norm2.eps, device),
            Linear.from_torch(blk.mlp.lin1.weight, blk.mlp.lin1.bias, device, wdtype),
            Linear.from_torch(blk.mlp.lin2.weight, blk.mlp.lin2.bias, device, wdtype),
        )

    def __call__(self, x, consts: dict[AttentionGeometry, AttentionConstants], prec: Precision, device):
        cfg = prec.kernel_config(device)
        windowed = self.attn.geometry is WINDOWED
        h = self.norm1(x, cfg)
        if windowed:
            h = window_partition(h)
        h = self.attn(h, consts[self.attn.geometry], prec, device)
        if windowed:
            h = window_unpartition(h)
        x = ttnn.add(x, h)
        h = ttnn.gelu(self.fc1(self.norm2(x, cfg), cfg), fast_and_approximate_mode=prec.approx)
        return ttnn.add(x, self.fc2(h, cfg))


def patch_rows(image: torch.Tensor) -> torch.Tensor:
    """(1, 3, 1024, 1024) -> (GRID, PATCH, GRID, PATCH * 3), host: the NHWC bytes in rows of one patch row each.
    A ROW_MAJOR page is one last-dim row, so NHWC would upload 1M pages of 3 values; this uploads 64K of 48, and
    is the first shape patch embedding needs."""
    return image.permute(0, 2, 3, 1).reshape(GRID, PATCH, GRID, PATCH * 3).contiguous()


@dataclass(frozen=True)
class PatchEmbed:
    proj: Linear
    pos_embed: ttnn.Tensor

    @classmethod
    def from_torch(cls, enc: ImageEncoderViT, device, wdtype) -> "PatchEmbed":
        conv = enc.patch_embed.proj
        w = conv.weight.permute(0, 2, 3, 1).reshape(DIM, PATCH * PATCH * 3)
        pos = to_device(enc.pos_embed.reshape(1, GRID * GRID, DIM), device)
        return cls(Linear.from_torch(w, conv.bias, device, wdtype), pos)

    def __call__(self, rows, prec: Precision, device):
        """rows: the image as patch_rows lays it out, ROW_MAJOR -> (patch embedding, embedding + pos), both
        (1, 4096, 768)."""
        x = ttnn.reshape(ttnn.permute(rows, (0, 2, 1, 3)), (1, GRID * GRID, PATCH * PATCH * 3))
        x = self.proj(ttnn.to_layout(x, ttnn.TILE_LAYOUT), prec.kernel_config(device))
        return x, ttnn.add(x, self.pos_embed)


@dataclass(frozen=True)
class Neck:
    conv1: Linear
    ln1: LayerNorm
    conv2_weight: ttnn.Tensor
    ln2: LayerNorm
    channels: int
    prepared: dict = field(default_factory=dict, compare=False)  # conv2 weight in conv2d's device layout

    @classmethod
    def from_torch(cls, neck, device, wdtype) -> "Neck":
        c1, n1, c2, n2 = neck
        return cls(
            Linear.from_torch(c1.weight[:, :, 0, 0], None, device, wdtype),
            LayerNorm.from_torch(n1.weight, n1.bias, n1.eps, device),
            ttnn.from_torch(c2.weight.detach().float(), dtype=ttnn.bfloat16),
            LayerNorm.from_torch(n2.weight, n2.bias, n2.eps, device),
            c2.out_channels,
        )

    def __call__(self, x, prec: Precision, device):
        """(1, 4096, 768) -> image embedding (1, 4096, 256), raster order (NHWC flattened)."""
        cfg = prec.kernel_config(device)
        c = self.channels
        x = self.ln1(self.conv1(x, cfg), cfg)
        prepared = self.prepared.get("weight")
        x = ttnn.conv2d(
            input_tensor=ttnn.reshape(x, (1, GRID, GRID, c)),
            weight_tensor=self.conv2_weight if prepared is None else prepared,
            in_channels=c,
            out_channels=c,
            device=device,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            batch_size=1,
            input_height=GRID,
            input_width=GRID,
            conv_config=ttnn.Conv2dConfig(weights_dtype=prec.weights),
            compute_config=cfg,
            groups=1,
            return_weights_and_bias=prepared is None,
        )
        if prepared is None:  # conv2d re-lays out a host weight on every call; keep its device copy from the first
            x, (self.prepared["weight"], _) = x
        x = ttnn.to_layout(ttnn.reshape(ttnn.to_memory_config(x, ttnn.DRAM_MEMORY_CONFIG), (1, GRID * GRID, c)), ttnn.TILE_LAYOUT)
        return self.ln2(x, cfg)


@dataclass(frozen=True)
class ImageEncoder:
    patch_embed: PatchEmbed
    blocks: tuple[Block, ...]
    neck: Neck
    consts: dict
    prec: Precision
    device: object

    @classmethod
    def from_torch(cls, enc: ImageEncoderViT, device, prec: Precision) -> "ImageEncoder":
        if prec.activations != ttnn.bfloat16:
            raise ValueError(f"the encoder runs bfloat16 activations only, not {prec.activations}")
        w = prec.weights
        return cls(
            PatchEmbed.from_torch(enc, device, w),
            tuple(Block.from_torch(b, device, w) for b in enc.blocks),
            Neck.from_torch(enc.neck, device, w),
            {g: AttentionConstants.build(g, device) for g in (WINDOWED, GLOBAL)},
            prec,
            device,
        )

    def upload_image(self, image: torch.Tensor) -> ttnn.Tensor:
        """(1, 3, 1024, 1024) f32 host -> patch_rows ROW_MAJOR on device."""
        return to_device(patch_rows(image), self.device, layout=ttnn.ROW_MAJOR_LAYOUT)

    def embed(self, rows):
        return self.patch_embed(rows, self.prec, self.device)

    def block(self, i: int, x):
        return self.blocks[i](x, self.consts, self.prec, self.device)

    def run_neck(self, x):
        return self.neck(x, self.prec, self.device)

    def __call__(self, image: torch.Tensor, on_stage=None):
        """image (1, 3, 1024, 1024) -> embedding (1, 4096, 256). on_stage(name, tensor) sees every stage output."""
        return self.forward(self.upload_image(image), on_stage)

    def forward(self, rows, on_stage=None):
        """The device part of __call__, from the uploaded image (upload_image), so a trace can capture it."""
        emit = on_stage or (lambda name, t: None)
        patches, x = self.embed(rows)
        emit("encoder.patch_embed", patches)
        emit("encoder.block00.in", x)
        for i in range(len(self.blocks)):
            x = self.block(i, x)
            emit(f"encoder.block{i:02d}", x)
        x = self.run_neck(x)
        emit("encoder.neck", x)
        return x
