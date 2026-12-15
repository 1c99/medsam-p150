"""Match every tensor of the official medsam_vit_b.pth against HF transformers-format checkpoints by content hash."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

CANDIDATES = {
    "wanglab/medsam-vit-base": "de8488bca37bb1d4fb190f612c516126d739ce3b",
    "flaviagiammarino/medsam-vit-base": "a3cb4c518fc3ae8beaf1af0cd3a43867cfa28335",
}


def digest(t):
    t = t.detach().contiguous().cpu()
    return hashlib.sha256(t.numpy().tobytes() + str(tuple(t.shape)).encode()).hexdigest()


def main(official_path, out_path):
    official = torch.load(official_path, map_location="cpu", weights_only=True)
    off = Counter(digest(v) for v in official.values())
    report = {"official": {"path": str(official_path), "tensors": len(official),
                           "params": int(sum(v.numel() for v in official.values()))}}
    for repo, rev in CANDIDATES.items():
        sd = torch.load(hf_hub_download(repo, "pytorch_model.bin", revision=rev), map_location="cpu", weights_only=True)
        hf = Counter(digest(v) for v in sd.values())
        matched = sum((off & hf).values())
        report[repo] = {"revision": rev, "tensors": len(sd),
                        "params": int(sum(v.numel() for v in sd.values())),
                        "official_tensors_matched_bit_exact": matched,
                        "official_tensors_unmatched": sum(off.values()) - matched}
    Path(out_path).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
