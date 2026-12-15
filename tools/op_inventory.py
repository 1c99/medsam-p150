"""Trace MedSAM with torch.export and write OP_INVENTORY.md: every distinct aten op, its shapes/dtypes,
counts and owning modules, mapped to the TTNN op that would implement it. Each TTNN name is checked
against the nanobind registrations in a tt-metal checkout (default: the read-only clone at
env/tt-metal-src), so a typo or a removed op shows up as a gap.

  python tools/op_inventory.py [--tt-metal PATH] [--out OP_INVENTORY.md]
"""

import argparse
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import torch

from tt_medsam.reference.model import MedSAMReference

REPO = Path(__file__).resolve().parents[1]
TT_METAL = Path(__file__).resolve().parents[3] / "env" / "tt-metal-src"
HOST = "host"

# aten op -> (TTNN ops, note). HOST: constant or prompt-side work that stays on the host.
MAPPING: dict[str, tuple[tuple[str, ...], str]] = {
    "aten.conv2d.default": (("ttnn.fold", "ttnn.linear", "ttnn.conv2d"),
                            "patch embed 16x16/s16 = fold + linear (vit demo); neck 1x1 = linear; neck 3x3 = conv2d"),
    "aten.linear.default": (("ttnn.linear",), ""),
    "aten.matmul.default": (("ttnn.matmul",), "attention QK^T / AV and hypernetwork mask product"),
    "aten.einsum.default": (("ttnn.matmul",), "rel-pos q.Rh / q.Rw; folded into SDPA via relpos_sdpa.augment_qk"),
    "aten.index.Tensor": ((HOST,), "get_rel_pos gather of constant rel_pos tables: precompute Rh/Rw at load"),
    "aten.softmax.int": (("ttnn.softmax", "ttnn.transformer.scaled_dot_product_attention"), "fused into SDPA in the encoder"),
    "aten.layer_norm.default": (("ttnn.layer_norm",), ""),
    "aten.mean.dim": (("ttnn.layer_norm",), "LayerNorm2d (neck, upscaling): layer_norm over C in NHWC"),
    "aten.pow.Tensor_Scalar": (("ttnn.layer_norm",), "LayerNorm2d variance"),
    "aten.sqrt.default": (("ttnn.layer_norm",), "LayerNorm2d"),
    "aten.gelu.default": (("ttnn.gelu",), "exact erf GELU upstream; check approximate mode"),
    "aten.relu.default": (("ttnn.relu",), "mask-decoder MLPs"),
    "aten.add.Tensor": (("ttnn.add",), ""),
    "aten.add_.Tensor": ((HOST,), "prompt encoder corner embeddings"),
    "aten.sub.Tensor": (("ttnn.subtract",), ""),
    "aten.mul.Tensor": (("ttnn.multiply",), ""),
    "aten.div.Tensor": (("ttnn.div",), ""),
    "aten.pad.default": (("ttnn.pad",), "window padding 64 -> 70 (zeros, attended to, never masked)"),
    "aten.permute.default": (("ttnn.permute",), ""),
    "aten.transpose.int": (("ttnn.transpose",), ""),
    "aten.reshape.default": (("ttnn.reshape",), ""),
    "aten.view.default": (("ttnn.reshape",), ""),
    "aten.unsqueeze.default": (("ttnn.reshape",), ""),
    "aten.flatten.using_ints": (("ttnn.reshape",), ""),
    "aten.expand.default": (("ttnn.expand",), ""),
    "aten.slice.Tensor": (("ttnn.slice",), "window unpad and token split"),
    "aten.unbind.int": (("ttnn.experimental.nlp_create_qkv_heads", "ttnn.slice"), "qkv split"),
    "aten.select.int": (("ttnn.slice",), ""),
    "aten.cat.default": (("ttnn.concat",), ""),
    "aten.stack.default": (("ttnn.concat",), "hypernetwork outputs"),
    "aten.repeat_interleave.self_int": (("ttnn.repeat_interleave",), "no-op at one box per image"),
    "aten.conv_transpose2d.input": (("ttnn.conv_transpose2d",), "output_upscaling 2x2/s2, twice"),
    "aten.to.dtype": (("ttnn.typecast",), ""),
    "aten.sin.default": ((HOST,), "prompt / dense PE (Fourier features)"),
    "aten.cos.default": ((HOST,), "prompt / dense PE"),
    "aten.cumsum.default": ((HOST,), "dense PE grid; constant per model"),
    "aten.ones.default": ((HOST,), "dense PE grid"),
    "aten.empty.memory_format": ((HOST,), "prompt encoder"),
    "aten.copy_.default": ((HOST,), "prompt encoder"),
    "aten.clone.default": ((HOST,), "prompt encoder"),
    "aten._assert_tensor_metadata.default": ((HOST,), "export bookkeeping, no compute"),
    "aten.contiguous.default": (("ttnn.to_memory_config",), "layout change only"),
    "<built-in function getitem>": ((HOST,), "Python tuple indexing, no compute"),
}

BIND = re.compile(r'bind_\w*<\s*"([A-Za-z0-9_]+)"\s*(?:,\s*"([A-Za-z0-9_.]+)")?')
PY_REGISTER = re.compile(r'register_python_operation\(\s*name\s*=\s*"(ttnn\.[A-Za-z0-9_.]+)"')


def ttnn_names(tt_metal: Path) -> set[str]:
    names = set()
    for p in (tt_metal / "ttnn" / "cpp").rglob("*.cpp"):
        if "nanobind" not in str(p):
            continue
        for name, prefix in BIND.findall(p.read_text(errors="ignore")):
            names.add((prefix or "ttnn.") + name)
    for p in (tt_metal / "ttnn" / "ttnn").rglob("*.py"):
        names.update(PY_REGISTER.findall(p.read_text(errors="ignore")))
    return names


class Decoder(torch.nn.Module):
    def __init__(self, sam):
        super().__init__()
        self.sam = sam

    def forward(self, embedding, boxes):
        sparse, dense = self.sam.prompt_encoder(points=None, boxes=boxes[:, None, :], masks=None)
        return self.sam.mask_decoder(image_embeddings=embedding, image_pe=self.sam.prompt_encoder.get_dense_pe(),
                                     sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense, multimask_output=False)[0]


def signature(node) -> str:
    def one(a):
        v = getattr(a, "meta", {}).get("val") if hasattr(a, "meta") else None
        if isinstance(v, torch.Tensor):
            return f"{tuple(v.shape)}:{str(v.dtype).removeprefix('torch.')}"
        return None
    parts = [s for s in (one(a) for a in node.args) if s]
    for a in node.args:
        if isinstance(a, (list, tuple)):
            parts += [s for s in (one(x) for x in a) if s]
    return ", ".join(parts)


def flat_args(node):
    out = []
    for a in list(node.args) + list(node.kwargs.values()):
        out += list(a) if isinstance(a, (list, tuple)) else [a]
    return out


def owner(node, prefix: str) -> str:
    stack = node.meta.get("nn_module_stack") or {}
    if not stack:
        return prefix
    path = list(stack.values())[-1][0]
    path = re.sub(r"\.(\d+)", r"[\1]", path.removeprefix("L['self']").removeprefix("sam.").lstrip("."))
    return re.sub(r"blocks\[\d+\]", "blocks[*]", path) or prefix


def trace(model: MedSAMReference):
    graphs = {
        "image_encoder": torch.export.export(model.sam.image_encoder, (torch.rand(1, 3, 1024, 1024),), strict=False),
        "prompt_encoder + mask_decoder": torch.export.export(
            Decoder(model.sam), (torch.rand(1, 256, 64, 64), torch.tensor([[100.0, 100.0, 500.0, 600.0]])), strict=False),
    }
    rows = {}
    for gname, ep in graphs.items():
        dynamic = set(ep.graph_signature.user_inputs)
        for node in ep.graph.nodes:
            if node.op != "call_function":
                continue
            if any(isinstance(a, torch.fx.Node) and a.name in dynamic for a in flat_args(node)):
                dynamic.add(node.name)
                key = (gname, str(node.target))
            else:
                key = (f"{gname}: load-time constants (no dependence on image or box)", str(node.target))
            r = rows.setdefault(key, {"count": 0, "shapes": Counter(), "owners": set()})
            r["count"] += 1
            r["shapes"][signature(node)] += 1
            r["owners"].add(owner(node, gname))
    return rows


def render(rows: dict, known: set[str], tt_metal: Path) -> str:
    sha = subprocess.run(["git", "-C", str(tt_metal), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    lines = [
        "# MedSAM op inventory",
        "",
        "Generated by `tools/op_inventory.py` from `torch.export` (ATen IR, no decompositions) of the fp32 reference",
        "at batch 1, one box. TTNN names were checked against nanobind registrations in tt-metal "
        f"`{sha or 'unknown'}`. `host` means constant or prompt-side work kept off the device.",
        "",
    ]
    gaps = []
    by_graph = defaultdict(list)
    for (g, op), r in rows.items():
        by_graph[g].append((op, r))
    by_graph = dict(sorted(by_graph.items(), key=lambda kv: "constants" in kv[0]))
    for g, items in by_graph.items():
        lines += [f"## {g}", "", "| aten op | count | shapes (input:dtype) x occurrences | modules | TTNN | verified | note |",
                  "|---|---|---|---|---|---|---|"]
        for op, r in sorted(items, key=lambda x: -x[1]["count"]):
            ttnn_ops, note = ((HOST,), "precompute once at weight load") if "constants" in g else MAPPING.get(op, ((), "UNMAPPED"))
            checks = [o == HOST or o in known for o in ttnn_ops]
            verified = "yes" if ttnn_ops and all(checks) else "NO"
            if verified == "NO":
                gaps.append(f"`{op}` -> {', '.join(ttnn_ops) or 'nothing'} ({note or 'name not found'})")
            shapes = "<br>".join(f"{s} x{n}" for s, n in r["shapes"].most_common(4))
            if len(r["shapes"]) > 4:
                shapes += f"<br>... {len(r['shapes']) - 4} more"
            lines.append(f"| `{op}` | {r['count']} | {shapes} | {', '.join(sorted(r['owners']))[:160]} | "
                         f"{', '.join(f'`{o}`' for o in ttnn_ops)} | {verified} | {note} |")
        lines.append("")
    lines += ["## Gaps", ""] + ([f"- {g}" for g in gaps] if gaps else ["- None: every mapped TTNN op name is registered."])
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tt-metal", type=Path, default=TT_METAL)
    ap.add_argument("--out", type=Path, default=REPO / "OP_INVENTORY.md")
    args = ap.parse_args()
    known = ttnn_names(args.tt_metal)
    assert "ttnn.linear" in known and "ttnn.transformer.scaled_dot_product_attention" in known, "binding scan found nothing"
    args.out.write_text(render(trace(MedSAMReference()), known, args.tt_metal))
    print(f"wrote {args.out} ({len(known)} TTNN names scanned)")


if __name__ == "__main__":
    main()
