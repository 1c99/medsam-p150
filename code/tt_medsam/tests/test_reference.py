import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from tt_medsam.reference.bf16 import Bf16Rounding, round_bf16
from tt_medsam.reference.relpos_sdpa import attention_forward_sdpa
from tt_medsam.reference.segment_anything.modeling.image_encoder import Attention

from tt_medsam.tt.stages import GOLDENS

SAMPLES = Path(__file__).parents[1] / "samples"


def _goldens_complete(root: Path = GOLDENS) -> bool:
    """The manifest is committed, but the .npy files over 5 MB are gitignored: a clean clone has only part of them."""
    if not (root / "manifest.json").is_file():
        return False
    samples = json.loads((root / "manifest.json").read_text())["samples"]
    return all((root / sid / f"{stage}.npy").is_file() for sid, sample in samples.items() for stage in sample["stages"])


def test_goldens_guard_checks_every_manifest_sample(tmp_path):
    manifest = {"samples": {"a": {"stages": ["x"]}, "b": {"stages": ["y"]}}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "a").mkdir()
    np.save(tmp_path / "a" / "x.npy", np.zeros(1))
    assert not _goldens_complete(tmp_path)
    (tmp_path / "b").mkdir()
    np.save(tmp_path / "b" / "y.npy", np.zeros(1))
    assert _goldens_complete(tmp_path)


needs_goldens = pytest.mark.skipif(not _goldens_complete(),
                                   reason="eval/goldens is incomplete (the large .npy files are gitignored): "
                                          "run code/scripts/make_goldens.py with the checkpoint")
needs_checkpoint = pytest.mark.skipif(not os.environ.get("MEDSAM_CKPT"), reason="set MEDSAM_CKPT to the pinned checkpoint")


def random_attention(size: int) -> Attention:
    torch.manual_seed(size)
    attn = Attention(768, num_heads=12, qkv_bias=True, use_rel_pos=True, input_size=(size, size)).eval()
    with torch.no_grad():
        attn.rel_pos_h.normal_(std=0.5)
        attn.rel_pos_w.normal_(std=0.5)
    return attn


@pytest.mark.parametrize("size,batch", [(14, 25), (64, 1)], ids=["window14x25", "global64"])
def test_relpos_as_augmented_sdpa_matches_upstream_attention(size, batch):
    attn = random_attention(size)
    x = torch.randn(batch, size, size, 768)
    with torch.no_grad():
        ref = attn(x)
        got = attention_forward_sdpa(attn, x)
    assert (ref - got).abs().max() < 1e-4, float((ref - got).abs().max())


def test_bf16_emulated_linear_matches_native_bf16_within_one_ulp():
    torch.manual_seed(0)
    lin = torch.nn.Linear(768, 2304)
    x = torch.randn(256, 768)
    native = torch.nn.functional.linear(x.bfloat16(), lin.weight.bfloat16(), lin.bias.bfloat16()).float()
    with Bf16Rounding():
        emulated = torch.nn.functional.linear(round_bf16(x), round_bf16(lin.weight), round_bf16(lin.bias))
    assert torch.equal(emulated, round_bf16(emulated))
    ulp = native.abs() * 2.0**-7
    assert ((emulated - native).abs() <= ulp + 1e-30).float().mean() > 0.99


def test_bf16_rounding_keeps_inplace_view_semantics():
    with Bf16Rounding():
        base = torch.zeros(2, 3)
        base[:, 0] += 1.0
    assert base[:, 0].tolist() == [1.0, 1.0]


@needs_checkpoint
@needs_goldens
def test_reference_is_deterministic_and_matches_committed_goldens():
    from tt_medsam.reference.model import MedSAMReference

    manifest = json.loads((GOLDENS / "manifest.json").read_text())
    model = MedSAMReference(precision="fp32")
    sample_id, sample = next(iter(manifest["samples"].items()))
    image = torch.from_numpy(np.load(GOLDENS / sample_id / "input.image.npy"))
    boxes = torch.tensor([sample["box_1024"]])
    first = model(image, boxes).numpy()
    second = model(image, boxes).numpy()
    assert np.array_equal(first, second), "two fp32 CPU runs differ"
    expected = sample["stages"]["decoder.low_res_logits"]["sha256"]
    assert hashlib.sha256(np.ascontiguousarray(first).tobytes()).hexdigest() == expected


@needs_checkpoint
@needs_goldens
@pytest.mark.parametrize("block,previous", [(0, "encoder.block00.in"), (2, "encoder.block01")], ids=["window", "global"])
def test_relpos_as_augmented_sdpa_matches_golden_attention_with_real_weights(block, previous):
    from tt_medsam.reference.model import MedSAMReference
    from tt_medsam.reference.segment_anything.modeling.image_encoder import window_partition

    manifest = json.loads((GOLDENS / "manifest.json").read_text())
    sample_id = next(iter(manifest["samples"]))
    blk = MedSAMReference(precision="fp32").sam.image_encoder.blocks[block]
    x = torch.from_numpy(np.load(GOLDENS / sample_id / f"{previous}.npy"))
    expected = torch.from_numpy(np.load(GOLDENS / sample_id / f"encoder.block{block:02d}.attn.npy"))
    with torch.no_grad():
        x = blk.norm1(x)
        if blk.window_size:
            x, _ = window_partition(x, blk.window_size)
        got = attention_forward_sdpa(blk.attn, x)
    assert (got - expected).abs().max() < 1e-3, float((got - expected).abs().max())


@needs_checkpoint
@pytest.mark.parametrize("ref_json", sorted(SAMPLES.glob("*.reference.json")), ids=lambda p: p.stem)
def test_sample_files_reproduce_their_reference_json(ref_json):
    from skimage import io

    from tt_medsam.host.postprocess import logits_to_mask
    from tt_medsam.host.preprocess import box_1024_from_mask, image_to_input
    from tt_medsam.reference.model import MedSAMReference

    ref = json.loads(ref_json.read_text())
    image = io.imread(ref_json.parent / ref["input"])
    gt = io.imread(ref_json.parent / ref["input"].replace(".png", ".gt.png")) > 0
    box = box_1024_from_mask(gt)
    assert box.tolist() == ref["box_1024_xyxy"]
    logits = MedSAMReference(precision="fp32")(torch.from_numpy(image_to_input(image)), torch.from_numpy(box[None])).numpy()
    mask = logits_to_mask(logits, ref["height"], ref["width"])[0]
    assert hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest() == ref["reference"]["mask_sha256"]
