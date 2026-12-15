"""SAM attention with decomposed rel-pos written as one plain SDPA call, for the TTNN port.

Upstream adds rel_h[qh, kh] + rel_w[qw, kw] to q.k, with rel_h = q . Rh[qh, kh] and rel_w = q . Rw[qw, kw].
Appending [rel_h, rel_w] to q and [onehot(kh), onehot(kw)] to k makes the extra terms part of the
dot product, so a fused SDPA kernel can run without a materialized (heads, N, N) bias. At the
4 global layers that bias would be 12 x 4096 x 4096 per image.
"""

import torch
import torch.nn.functional as F

from tt_medsam.reference.segment_anything.modeling.image_encoder import Attention, get_rel_pos


def augment_qk(q: torch.Tensor, k: torch.Tensor, rel_pos_h: torch.Tensor, rel_pos_w: torch.Tensor,
               hw: tuple[int, int], scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """q, k: (B, heads, H*W, d) -> (B, heads, H*W, d + H + W), to be used with SDPA scale=1."""
    h, w = hw
    b, n_heads, n, d = q.shape
    rh = get_rel_pos(h, h, rel_pos_h)
    rw = get_rel_pos(w, w, rel_pos_w)
    r_q = q.reshape(b, n_heads, h, w, d)
    rel_h = torch.einsum("bnhwc,hkc->bnhwk", r_q, rh).reshape(b, n_heads, n, h)
    rel_w = torch.einsum("bnhwc,wkc->bnhwk", r_q, rw).reshape(b, n_heads, n, w)
    idx = torch.arange(n, device=q.device)
    onehot_h = F.one_hot(idx // w, h).to(k.dtype).expand(b, n_heads, n, h)
    onehot_w = F.one_hot(idx % w, w).to(k.dtype).expand(b, n_heads, n, w)
    return torch.cat([q * scale, rel_h, rel_w], dim=-1), torch.cat([k, onehot_h, onehot_w], dim=-1)


def attention_forward_sdpa(attn: Attention, x: torch.Tensor) -> torch.Tensor:
    """Drop-in for upstream Attention.forward. x: (B, H, W, C)."""
    b, h, w, _ = x.shape
    qkv = attn.qkv(x).reshape(b, h * w, 3, attn.num_heads, -1).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    q_aug, k_aug = augment_qk(q, k, attn.rel_pos_h, attn.rel_pos_w, (h, w), attn.scale)
    out = F.scaled_dot_product_attention(q_aug, k_aug, v, scale=1.0)
    return attn.proj(out.permute(0, 2, 1, 3).reshape(b, h, w, -1))
