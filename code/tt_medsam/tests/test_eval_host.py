# SPDX-License-Identifier: Apache-2.0
"""code/scripts/eval.py and compare_bf16_runs.py on the host: the fp32 pairing and where runs are read from."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def script(name: str):
    path = SCRIPTS / f"{name}.py"
    if not path.is_file():
        pytest.skip("code/scripts is not shipped")
    pytest.importorskip("SimpleITK")
    pytest.importorskip("cc3d")
    spec = importlib.util.spec_from_file_location(f"medsam_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_eval_refuses_to_run_when_an_fp32_reference_is_missing(tmp_path, monkeypatch):
    ev = script("eval")
    monkeypatch.setattr(ev, "RUNS", tmp_path)
    (tmp_path / "cpu_fp32").mkdir()
    np.save(tmp_path / "cpu_fp32" / "a.npy", np.zeros((1, 1, 256, 256), np.float32))
    label = np.zeros((1, 64, 64), np.uint8)
    label[0, 20:40, 20:40] = 1
    case = SimpleNamespace(image_u8=np.full((1, 64, 64), 9, np.uint8), label=label, spacing_yx_mm=(1.0, 1.0))
    monkeypatch.setattr(ev, "load_case", lambda case_id: case)
    calls = []
    backend = lambda image, box: calls.append(1) or np.zeros((1, 1, 256, 256), np.float32)  # noqa: E731
    samples = [{"id": "a", "case": "c", "z": 0}, {"id": "b", "case": "c", "z": 0}]
    with pytest.raises(FileNotFoundError, match="cpu_fp32.*b"):
        ev.evaluate_split("tt_fast", backend, samples)
    assert not calls, "the backend ran before the missing reference was reported"


def test_compare_bf16_runs_reads_runs_under_medsam_data(tmp_path, monkeypatch):
    import tt_medsam.data.msd_spleen as msd

    monkeypatch.setattr(msd, "DEFAULT_ROOT", tmp_path / "medsam-data" / "Task09_Spleen")  # as MEDSAM_DATA sets it
    assert script("compare_bf16_runs").RUNS == tmp_path / "medsam-data" / "runs"


def test_ids_select_slices_in_split_order_and_unknown_ids_are_refused():
    ev = script("eval")
    samples = [{"id": i, "case": "c", "z": 0} for i in ("a", "b", "c")]
    assert [s["id"] for s in ev.select_samples(samples, ["c", "a"])] == ["a", "c"]
    assert ev.select_samples(samples, None) == samples
    with pytest.raises(ValueError, match="zz"):
        ev.select_samples(samples, ["a", "zz"])


def test_rows_carry_iou_pred_and_its_error_against_the_fp32_reference(tmp_path, monkeypatch):
    ev = script("eval")
    monkeypatch.setattr(ev, "RUNS", tmp_path)
    (tmp_path / "cpu_fp32").mkdir()
    logits = np.full((1, 1, 256, 256), -5.0, np.float32)
    logits[..., 80:160, 80:160] = 5.0
    for i in ("a", "b"):
        np.save(tmp_path / "cpu_fp32" / f"{i}.npy", logits)
    (tmp_path / "cpu_fp32" / "a.iou.json").write_text('{"iou_pred": [0.90]}')
    label = np.zeros((1, 64, 64), np.uint8)
    label[0, 20:40, 20:40] = 1
    case = SimpleNamespace(image_u8=np.full((1, 64, 64), 9, np.uint8), label=label, spacing_yx_mm=(1.0, 1.0))
    monkeypatch.setattr(ev, "load_case", lambda case_id: case)
    backend = lambda image, box: (logits, np.array([0.875], np.float32))  # noqa: E731
    r = ev.evaluate_split("tt_fast", backend, [{"id": "a", "case": "c", "z": 0}, {"id": "b", "case": "c", "z": 0}])
    a, b = r["samples"]
    assert a["iou_pred"] == pytest.approx(0.875) and a["vs_fp32"]["iou_abs_err"] == pytest.approx(0.025)
    assert "iou_abs_err" not in b["vs_fp32"], "no fp32 IoU on disk for b, so no error is claimed"
    assert r["vs_fp32"]["iou_abs_err"]["n"] == 1 and r["vs_fp32"]["iou_abs_err"]["max"] == pytest.approx(0.025)
    assert (tmp_path / "tt_fast" / "a.iou.json").is_file()
