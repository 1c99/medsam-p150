"""bf16 emulation: compute every aten op in fp32, round each fp32 result to the nearest bf16 value.

Native torch bf16 on this CPU takes ~225 s per forward because its bf16 bmm is ~90x slower than
fp32 on the 4096-token global attention. Rounding at op boundaries models the same storage
precision (bf16 tensors, fp32 accumulation inside an op) at fp32 speed.
eval.py --backend cpu_bf16native runs native bf16 on a subset to check this.
"""

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_map


def round_bf16(t):
    if isinstance(t, torch.Tensor) and t.dtype == torch.float32:
        return t.to(torch.bfloat16).to(torch.float32)
    return t


class Bf16Rounding(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func.is_view:
            return out
        if any(r.alias_info is not None for r in func._schema.returns):
            tree_map(lambda t: t.copy_(round_bf16(t)) if isinstance(t, torch.Tensor) and t.dtype == torch.float32 else t, out)
            return out
        return tree_map(round_bf16, out)


@torch.no_grad()
def round_module_params(module: torch.nn.Module) -> torch.nn.Module:
    for p in module.parameters():
        p.copy_(round_bf16(p))
    for b in module.buffers():
        b.copy_(round_bf16(b))
    return module
