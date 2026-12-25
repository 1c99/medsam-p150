# SPDX-License-Identifier: Apache-2.0
"""tt_medsam.tt host logic against a fake ``ttnn`` module (no device, no tt-metal): what is sent to ttnn, not numerics."""
import sys
import types
from types import SimpleNamespace

import pytest


class Placeholder:
    """``ttnn.X.Y`` constants: any attribute is another placeholder named by its path."""

    def __init__(self, name):
        self.name = name

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return Placeholder(f"{self.name}.{name}")

    def __repr__(self):
        return self.name


class FakeTtnn(types.ModuleType):
    """Any attribute not set explicitly is a placeholder, enough for module-level constants and annotations."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return Placeholder(name)


@pytest.fixture
def fake_ttnn(monkeypatch):
    fake = FakeTtnn("ttnn")
    fake.Tensor = type("Tensor", (), {})
    monkeypatch.setitem(sys.modules, "ttnn", fake)
    for name in [m for m in sys.modules if m.startswith("tt_medsam.tt")]:
        monkeypatch.delitem(sys.modules, name)
    return fake


def test_neck_prepares_its_conv_weight_on_the_first_image_and_reuses_it(fake_ttnn):
    sent = []

    def conv2d(**kw):
        sent.append(kw["weight_tensor"])
        return ("conv_out", ("device_weight", None)) if kw.get("return_weights_and_bias") else "conv_out"

    fake_ttnn.conv2d = conv2d
    fake_ttnn.reshape = lambda x, shape: x
    fake_ttnn.to_memory_config = lambda x, mem: x
    fake_ttnn.to_layout = lambda x, layout: x
    fake_ttnn.Conv2dConfig = lambda **kw: kw
    from tt_medsam.tt.encoder import Neck

    same = lambda x, cfg: x  # noqa: E731
    neck = Neck.__new__(Neck)
    Neck.__init__(neck, conv1=same, ln1=same, conv2_weight="host_weight", ln2=same, channels=256)
    prec = SimpleNamespace(kernel_config=lambda device: None, weights="bfloat8_b")
    assert neck("image 1", prec, "device") == "conv_out"
    assert neck("image 2", prec, "device") == "conv_out"
    assert neck("image 3", prec, "device") == "conv_out"
    assert sent == ["host_weight", "device_weight", "device_weight"]


def device_opener(fake_ttnn, opened, grid=(12, 10)):
    class Device:
        def __init__(self, **kw):
            self.kw, self.closed = kw, False

        def compute_with_storage_grid_size(self):
            if isinstance(grid, Exception):
                raise grid
            return SimpleNamespace(x=grid[0], y=grid[1])

        def arch(self):
            return "Arch.BLACKHOLE"

    fake_ttnn.DispatchCoreConfig = lambda kind: ("DispatchCoreConfig", kind.name)
    fake_ttnn.open_device = lambda **kw: opened.append(Device(**kw)) or opened[-1]
    fake_ttnn.close_device = lambda dev: setattr(dev, "closed", True)


@pytest.mark.parametrize("env,kind", [(None, "DispatchCoreType.WORKER"), ("", "DispatchCoreType.WORKER"),
                                      ("auto", "DispatchCoreType.WORKER"), ("eth", "DispatchCoreType.ETH"),
                                      ("worker", "DispatchCoreType.WORKER"), (" Worker ", "DispatchCoreType.WORKER")])
def test_medsam_dispatch_selects_the_dispatch_core_type(fake_ttnn, monkeypatch, env, kind):
    opened = []
    device_opener(fake_ttnn, opened)
    if env is None:
        monkeypatch.delenv("MEDSAM_DISPATCH", raising=False)
    else:
        monkeypatch.setenv("MEDSAM_DISPATCH", env)
    from tt_medsam.tt.common import open_device

    open_device(3)
    assert opened[0].kw["dispatch_core_config"] == ("DispatchCoreConfig", kind)
    assert opened[0].kw["device_id"] == 3 and opened[0].kw["l1_small_size"] == 32768


def test_unknown_medsam_dispatch_is_refused_before_the_device_opens(fake_ttnn, monkeypatch):
    opened = []
    device_opener(fake_ttnn, opened)
    monkeypatch.setenv("MEDSAM_DISPATCH", "fast")
    from tt_medsam.tt.common import open_device

    with pytest.raises(ValueError, match="MEDSAM_DISPATCH"):
        open_device()
    assert not opened


@pytest.fixture
def tt_backend(fake_ttnn, monkeypatch):
    """api._Tt with the reference and TtMedSAM replaced: only the device lifecycle is real."""
    import tt_medsam.reference.model as ref_model

    monkeypatch.setattr(ref_model, "MedSAMReference", lambda *a, **k: SimpleNamespace(sam=None))
    import tt_medsam.tt.model as tt_model

    monkeypatch.setattr(tt_model, "TtMedSAM", lambda ref, device, profile: SimpleNamespace(device=device))
    from tt_medsam.api import _Tt

    return _Tt


def test_device_info_reports_the_dispatch_and_grid_actually_used(fake_ttnn, tt_backend, monkeypatch):
    opened = []
    device_opener(fake_ttnn, opened, grid=(11, 10))
    monkeypatch.setenv("MEDSAM_DISPATCH", "worker")
    info = tt_backend("ckpt", "fast", 0).device_info
    assert (info["dispatch"], info["grid"]) == ("worker", [11, 10])


def test_device_info_reports_auto_as_the_dispatch_it_resolved_to(fake_ttnn, tt_backend, monkeypatch):
    opened = []
    device_opener(fake_ttnn, opened, grid=(11, 10))
    monkeypatch.delenv("MEDSAM_DISPATCH", raising=False)
    assert tt_backend("ckpt", "fast", 0).device_info["dispatch"] == "worker"


def test_tt_backend_closes_the_device_when_a_step_after_open_fails(fake_ttnn, tt_backend, monkeypatch):
    opened = []
    device_opener(fake_ttnn, opened, grid=RuntimeError("no grid"))
    monkeypatch.delenv("MEDSAM_DISPATCH", raising=False)
    with pytest.raises(RuntimeError, match="no grid"):
        tt_backend("ckpt", "fast", 0)
    assert opened and opened[0].closed, "the device stayed open after a failed build"


@pytest.fixture
def e2e(fake_ttnn, monkeypatch, tmp_path):
    """test_e2e_device imported on the host (its ttnn import is the fake); no test in it is run against a device."""
    import importlib

    monkeypatch.setenv("MEDSAM_SPLITS", str(tmp_path / "no-splits.json"))
    monkeypatch.delitem(sys.modules, "tt_medsam.tests.test_e2e_device", raising=False)
    return importlib.import_module("tt_medsam.tests.test_e2e_device")


def test_e2e_split_skips_without_data_by_default(e2e, monkeypatch):
    monkeypatch.delenv("MEDSAM_REQUIRE_DATA", raising=False)
    with pytest.raises(pytest.skip.Exception, match="no splits file"):
        e2e.test_split(None, "gate")


def test_e2e_split_fails_instead_of_skipping_when_data_is_required(e2e, monkeypatch):
    monkeypatch.setenv("MEDSAM_REQUIRE_DATA", "1")
    try:
        e2e.test_split(None, "gate")
    except pytest.skip.Exception:
        pytest.fail("test_split skipped although MEDSAM_REQUIRE_DATA=1")
    except pytest.fail.Exception as e:
        assert "no splits file" in str(e)
    else:
        pytest.fail("test_split ran without its data")


@pytest.mark.parametrize("err", [0.0, 0.000995, 0.02])
def test_iou_gate_passes_the_frozen_runs(e2e, err):
    e2e.check("sample.iou_pred_abs_err_vs_fp32", err)


@pytest.mark.parametrize("err", [0.15, float("nan")])
def test_iou_gate_fails_a_biased_or_non_finite_iou(e2e, err):
    with pytest.raises(AssertionError, match="iou_pred"):
        e2e.check("sample.iou_pred_abs_err_vs_fp32", err)


@pytest.mark.parametrize("split", ["gate", "heldout"])
def test_split_iou_gate_passes_small_errors(e2e, split):
    e2e.check(f"{split}.iou_pred_abs_err_vs_fp32_max", 0.000995)


@pytest.mark.parametrize("split", ["gate", "heldout"])
@pytest.mark.parametrize("err", [0.15, float("nan")])
def test_split_iou_gate_fails_a_biased_or_non_finite_iou(e2e, split, err):
    with pytest.raises(AssertionError, match="iou_pred"):
        e2e.check(f"{split}.iou_pred_abs_err_vs_fp32_max", err)


@pytest.mark.parametrize("split", ["gate", "heldout"])
def test_split_iou_gate_fails_a_prompt_mismatch_from_the_sim_run(e2e, split):
    """eval/sim/e2e_test_fast.sample.jsonl: tt iou_pred of box 0 vs the fp32 iou_pred of box 1 (grown 16 px)."""
    with pytest.raises(AssertionError, match="iou_pred"):
        e2e.check(f"{split}.iou_pred_abs_err_vs_fp32_max", abs(0.4609375 - 0.4257601797580719))


@pytest.fixture
def e2e_split(e2e, monkeypatch, tmp_path):
    """test_split over two fake slices: the cpu model is exact, the tt model differs only on the second slice."""
    import json

    import numpy as np

    from tt_medsam.data import msd_spleen

    splits = tmp_path / "splits.json"
    split = {"samples": [{"id": f"c_z{z}", "case": "c", "z": z} for z in (0, 1)]}
    splits.write_text(json.dumps({"gate": split, "heldout": split}))
    label = np.zeros((2, 64, 64), np.uint8)
    label[:, 20:40, 20:40] = 1
    monkeypatch.setattr(e2e, "SPLITS", splits)
    monkeypatch.setattr(msd_spleen, "DEFAULT_ROOT", tmp_path)
    monkeypatch.setattr(msd_spleen, "load_case", lambda _: SimpleNamespace(image_u8=label * 200, label=label))
    logits = np.linspace(-4.0, 4.0, 256 * 256, dtype=np.float32).reshape(1, 1, 256, 256)
    mask = label[0][None].astype(bool)

    def models(second):
        calls = []

        def tt(image, boxes):
            calls.append(1)
            out_logits, iou = logits.copy(), np.array([0.5], np.float32)
            if len(calls) == 2:
                second(out_logits, iou)
            return SimpleNamespace(masks=mask, low_res_logits=out_logits, iou_pred=iou)

        def ref(image, boxes):
            return SimpleNamespace(masks=mask, low_res_logits=logits, iou_pred=np.array([0.5], np.float32))

        return tt, ref

    return models


@pytest.mark.parametrize("split", ["gate", "heldout"])
def test_split_passes_when_every_slice_matches(e2e, e2e_split, split):
    e2e.test_split(e2e_split(lambda logits, iou: None), split)


@pytest.mark.parametrize("split", ["gate", "heldout"])
def test_split_pcc_gate_fails_nan_logits_on_a_later_slice(e2e, e2e_split, split):
    def nan_logits(logits, iou):
        logits[0, 0, 0, :3] = float("nan")

    with pytest.raises(AssertionError, match="logits_pcc"):
        e2e.test_split(e2e_split(nan_logits), split)


@pytest.mark.parametrize("split", ["gate", "heldout"])
def test_split_iou_gate_fails_a_nan_iou_on_a_later_slice(e2e, e2e_split, split):
    def nan_iou(logits, iou):
        iou[0] = float("nan")

    with pytest.raises(AssertionError, match="iou_pred"):
        e2e.test_split(e2e_split(nan_iou), split)


def test_patch_rows_is_the_nhwc_image_viewed_as_rows_of_patches(fake_ttnn):
    """Element [gh, ph, gw, pw * 3 + c] is pixel (gh * 16 + ph, gw * 16 + pw) of channel c: the same bytes as NHWC,
    in rows of 48 values (96-byte ROW_MAJOR pages on device) instead of 3."""
    import torch

    from tt_medsam.tt.encoder import patch_rows

    image = torch.randn(1, 3, 1024, 1024)
    rows = patch_rows(image)
    assert rows.shape == (64, 16, 64, 48) and rows.is_contiguous()
    assert torch.equal(rows.flatten(), image.permute(0, 2, 3, 1).flatten())
    for gh, ph, gw, pw, c in [(0, 0, 0, 0, 0), (3, 15, 7, 2, 1), (63, 15, 63, 15, 2)]:
        assert rows[gh, ph, gw, pw * 3 + c] == image[0, c, gh * 16 + ph, gw * 16 + pw]


def test_encoder_upload_and_trace_host_image_send_patch_rows_row_major(fake_ttnn):
    import torch

    from tt_medsam.tt.encoder import ImageEncoder
    from tt_medsam.tt.trace import host_image

    sent = []
    fake_ttnn.from_torch = lambda t, dtype=None, layout=None, device=None: sent.append((tuple(t.shape), dtype, layout))
    image = torch.zeros(1, 3, 1024, 1024)
    ImageEncoder.upload_image(SimpleNamespace(device="dev"), image)
    host_image(image)
    assert [s[0] for s in sent] == [(64, 16, 64, 48)] * 2
    assert {repr(s[2]) for s in sent} == {"ROW_MAJOR_LAYOUT"} and {repr(s[1]) for s in sent} == {"bfloat16"}


@pytest.mark.parametrize("profile", ["fast", "accurate"])
def test_info_reports_bf16_encoder_and_fp32_decoder_activations(fake_ttnn, tt_backend, profile):
    device_opener(fake_ttnn, [])
    precision = tt_backend("ckpt", profile, 0).precision
    assert (precision["encoder"]["activations"], precision["decoder"]["activations"]) == ("bfloat16", "float32")
    assert precision["decoder"]["weights"] == "bfloat16"


def test_decoder_tokens_and_trace_host_tokens_use_the_decoder_activation_dtype(fake_ttnn):
    """The trace copies host_tokens into the tensor upload_tokens made, so both must be the decoder's dtype."""
    import torch

    from tt_medsam.tt.decoder import MaskDecoder
    from tt_medsam.tt.profiles import PROFILES
    from tt_medsam.tt.trace import host_tokens

    sent = []
    fake_ttnn.from_torch = lambda t, dtype=None, layout=None, device=None: sent.append((tuple(t.shape), repr(dtype)))
    decoder = SimpleNamespace(output_tokens=torch.zeros(5, 256), prec=PROFILES["fast"].decoder, device="dev")
    sparse = torch.zeros(1, 2, 256)
    MaskDecoder.upload_tokens(decoder, sparse)
    host_tokens(SimpleNamespace(decoder=decoder, sparse_prompt=lambda box: sparse), torch.zeros(4))
    assert sent == [((1, 7, 256), "float32")] * 2


def test_decode_takes_iou_pred_from_the_host_fp32_head_on_the_device_iou_token(fake_ttnn):
    import torch

    from tt_medsam.tt.decoder import MaskDecoder
    from tt_medsam.tt.model import TtMedSAM

    head = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 4))
    token = torch.randn(1, 1, 256)
    fake_ttnn.add = lambda a, b: "src"
    fake_ttnn.to_torch = lambda t: t

    class Decoder:
        iou_head = head
        iou = MaskDecoder.iou

        def upload_tokens(self, sparse):
            return "tokens"

        def __call__(self, src, image_pe, tokens, on_stage=None):
            return torch.zeros(1, 1, 65536), token

    model = SimpleNamespace(decoder=Decoder(), dense="dense", image_pe="pe", sparse_prompt=lambda box: None)
    stages = {}
    _, iou = TtMedSAM.decode(model, "embedding", torch.zeros(2, 4), on_stage=stages.__setitem__)
    with torch.no_grad():
        want = head(token.reshape(1, 256))
    assert iou.dtype == torch.float32 and torch.equal(iou, torch.cat([want[:, :1]] * 2))
    assert torch.equal(stages["decoder.iou_head"], want)
