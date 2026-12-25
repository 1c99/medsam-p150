"""Per-stage agreement of the TTNN port with the phase-1 fp32 goldens, for each precision profile.

Every stage is fed its fp32 golden input (isolated), so one stage's error does not hide another's.
Gates live in test_pcc_device.gates.json: frozen at the first green run, never loosened.
Measured values go to $MEDSAM_STAGE_OUT/stage_pcc_<profile>.json (MEDSAM_STAGE_OUT=eval/sim records ttsim evidence);
unset, to a temp dir, so a plain test run never rewrites tracked evidence.

Runs on a device or ttsim only:
  code/scripts/sim.sh -m pytest -q code/tt_medsam/tests/test_pcc_device.py
  MEDSAM_TT_PROFILES=fast MEDSAM_TT_SAMPLE=spleen_8_z026 code/scripts/sim.sh -m pytest ...
"""

import copy
import json
import os
import tempfile
from pathlib import Path

import pytest
import torch

ttnn = pytest.importorskip("ttnn")

from tt_medsam.tt.stages import agreement, load_golden, to_golden_layout  # noqa: E402

GATES = json.loads((Path(__file__).with_suffix(".gates.json")).read_text())
RESULTS = Path(os.environ.get("MEDSAM_STAGE_OUT") or Path(tempfile.gettempdir()) / "tt_medsam" / "stage_pcc")
PROFILE_NAMES = os.environ.get("MEDSAM_TT_PROFILES", "fast,accurate").split(",")
SAMPLE = os.environ.get("MEDSAM_TT_SAMPLE", "spleen_10_z026")
BLOCK_INPUTS = ["encoder.block00.in"] + [f"encoder.block{i:02d}" for i in range(12)]
DECODER_STAGES = ("decoder.transformer.tokens", "decoder.transformer.image", "decoder.upscaled",
                  "decoder.iou_head", "decoder.low_res_logits")


def gate(profile: str, stage: str) -> dict:
    return GATES["gates"][profile][stage]


def record(profile: str, key: str, row: dict):
    """Written after every check, so a crashed or interrupted session keeps what it measured."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"stage_pcc_{profile}.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data.setdefault(SAMPLE, {})[key] = row
    path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")


def check(profile: str, stage: str, got_tt, *, residual_in: torch.Tensor | None = None, label: str = "") -> dict:
    """Compare a device tensor to the golden; for encoder blocks also the residual branch (output - input),
    because the identity path keeps the block output's PCC high even when attention is wrong."""
    want = load_golden(SAMPLE, stage)
    got = got_tt if isinstance(got_tt, torch.Tensor) else ttnn.to_torch(got_tt)  # the IoU head runs on the host
    got = to_golden_layout(stage, got, tuple(want.shape))
    row = {"stage": agreement(got, want).as_dict()}
    if residual_in is not None:
        row["delta"] = agreement(got - residual_in, want - residual_in).as_dict()
    record(profile, label + stage, row)
    return row


def passes(row: dict, g: dict) -> bool:
    ok = row["stage"]["pcc"] >= g["pcc_min"] and row["stage"]["nrmse"] <= g["nrmse_max"]
    if "delta_pcc_min" in g:
        ok &= row["delta"]["pcc"] >= g["delta_pcc_min"]
    return ok


def assert_gate(profile: str, stage: str, row: dict):
    g = gate(profile, stage)
    assert passes(row, g), f"{profile} {stage}: {row} vs gate {g}"


@pytest.fixture(scope="session")
def device():
    from tt_medsam.tt.common import open_device

    dev = open_device()
    yield dev
    ttnn.close_device(dev)


@pytest.fixture(scope="session")
def reference():
    from tt_medsam.reference.model import MedSAMReference

    return MedSAMReference(precision="fp32")


@pytest.fixture(scope="session")
def models(device, reference):
    from tt_medsam.tt.model import TtMedSAM
    from tt_medsam.tt.profiles import PROFILES

    cache = {}

    def get(profile: str):
        if profile not in cache:
            cache[profile] = TtMedSAM(reference, device, PROFILES[profile])
        return cache[profile]

    return get


def tokens(stage: str, device) -> ttnn.Tensor:
    from tt_medsam.tt.common import to_device

    t = load_golden(SAMPLE, stage)
    return to_device(t.reshape(1, -1, t.shape[-1]), device)


@pytest.mark.parametrize("profile", PROFILE_NAMES)
def test_patch_embed(profile, models):
    m = models(profile)
    patches, with_pos = m.encoder.embed(m.encoder.upload_image(load_golden(SAMPLE, "input.image")))
    assert_gate(profile, "encoder.patch_embed", check(profile, "encoder.patch_embed", patches))
    assert_gate(profile, "encoder.block00.in", check(profile, "encoder.block00.in", with_pos))


@pytest.mark.parametrize("block", range(12), ids=lambda i: f"block{i:02d}")
@pytest.mark.parametrize("profile", PROFILE_NAMES)
def test_encoder_block(profile, block, models, device):
    m = models(profile)
    stage = f"encoder.block{block:02d}"
    x = load_golden(SAMPLE, BLOCK_INPUTS[block])
    row = check(profile, stage, m.encoder.block(block, tokens(BLOCK_INPUTS[block], device)), residual_in=x)
    assert_gate(profile, stage, row)


@pytest.mark.parametrize("profile", PROFILE_NAMES)
def test_neck(profile, models, device):
    m = models(profile)
    assert_gate(profile, "encoder.neck", check(profile, "encoder.neck", m.encoder.run_neck(tokens("encoder.block11", device))))


@pytest.mark.parametrize("profile", PROFILE_NAMES)
def test_neck_reuses_its_prepared_conv_weight(profile, models, device):
    """The first neck call keeps conv2d's device copy of the 3x3 weight; later calls pass it back. The second call
    must give the first call's output exactly and pass the neck gate."""
    m = models(profile)
    m.encoder.neck.prepared.clear()  # test_neck may already have run: start from the host weight
    first = ttnn.to_torch(m.encoder.run_neck(tokens("encoder.block11", device)))
    second_tt = m.encoder.run_neck(tokens("encoder.block11", device))
    assert "weight" in m.encoder.neck.prepared
    second = ttnn.to_torch(second_tt)
    assert torch.equal(first, second), f"max |second - first| = {(second.float() - first.float()).abs().max()}"
    want = load_golden(SAMPLE, "encoder.neck")
    row = {"stage": agreement(to_golden_layout("encoder.neck", second, tuple(want.shape)), want).as_dict()}
    assert passes(row, gate(profile, "encoder.neck")), f"{profile} encoder.neck (reused weight): {row}"


@pytest.mark.parametrize("profile", PROFILE_NAMES)
def test_decoder_from_fp32_embedding(profile, models):
    m = models(profile)
    rows = {}
    m.decode(m.upload_embedding(load_golden(SAMPLE, "encoder.neck")), load_golden(SAMPLE, "input.boxes"),
             on_stage=lambda name, t: rows.__setitem__(name, check(profile, name, t)))
    assert set(rows) == set(DECODER_STAGES)
    for stage in DECODER_STAGES:
        assert_gate(profile, stage, rows[stage])


def test_prompt_encoder_host_matches_golden(reference):
    """The prompt encoder runs on host in fp32 with the upstream module, so it must reproduce the golden exactly."""
    pe = reference.sam.prompt_encoder
    with torch.no_grad():
        sparse, dense = pe(points=None, boxes=load_golden(SAMPLE, "input.boxes")[:, None, :], masks=None)
        image_pe = pe.get_dense_pe()
    for stage, t in (("prompt.sparse", sparse), ("prompt.dense", dense), ("prompt.image_pe", image_pe)):
        assert torch.equal(t, load_golden(SAMPLE, stage)), stage


def _perturbed_block(reference, device, profile: str, block: int, mutate):
    from tt_medsam.tt.encoder import Block
    from tt_medsam.tt.profiles import PROFILES

    blk = copy.deepcopy(reference.sam.image_encoder.blocks[block])
    with torch.no_grad():
        mutate(blk)
    return Block.from_torch(blk, device, PROFILES[profile].encoder.weights)


@pytest.mark.parametrize("profile", PROFILE_NAMES)
def test_negative_control_zeroed_rel_pos_fails_global_block_gate(profile, models, reference, device):
    m = models(profile)
    blk = _perturbed_block(reference, device, profile, 2, lambda b: b.attn.rel_pos_h.zero_())
    stage = "encoder.block02"
    out = blk(tokens(BLOCK_INPUTS[2], device), m.encoder.consts, m.encoder.prec, device)
    row = check(profile, stage, out, residual_in=load_golden(SAMPLE, BLOCK_INPUTS[2]), label="negative.zeroed_rel_pos_h:")
    assert not passes(row, gate(profile, stage)), f"zeroed rel_pos_h still passes the {stage} gate: {row}"


@pytest.mark.parametrize("profile", PROFILE_NAMES)
def test_negative_control_swapped_block_fails_gate(profile, models, device):
    m = models(profile)
    stage = "encoder.block00"
    row = check(profile, stage, m.encoder.block(1, tokens(BLOCK_INPUTS[0], device)),
                residual_in=load_golden(SAMPLE, BLOCK_INPUTS[0]), label="negative.block01_weights:")
    assert not passes(row, gate(profile, stage)), f"block 1 weights pass the {stage} gate: {row}"
