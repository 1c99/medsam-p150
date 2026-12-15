# SPDX-License-Identifier: Apache-2.0
"""tools/sim_results.py (not shipped): the pooled held-out summary and the e2e-test and server tables."""
import importlib.util
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[3] / "tools" / "sim_results.py"


@pytest.fixture(scope="module")
def sr():
    if not TOOL.is_file():
        pytest.skip("tools/ is not shipped")
    spec = importlib.util.spec_from_file_location("medsam_sim_results", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sample(i, mask, pcc, dsc, ref, iou=None):
    v = {"logits_pcc": pcc, "mask_dsc": mask, "dsc_ref": ref, "pixels_flipped": 1}
    if iou is not None:
        v["iou_abs_err"] = iou
    return {"id": i, "dsc": dsc, "nsd": 0.9, "vs_fp32": v}


def result(*samples):
    return {"splits": {"heldout": {"samples": list(samples)}}}


def test_pooled_counts_each_slice_once_and_patients_by_case(sr):
    a = result(sample("spleen_12_z064", 0.995, 0.9996, 0.92, 0.918), sample("spleen_12_z065", 0.992, 0.9997, 0.93, 0.93))
    b = result(sample("spleen_12_z064", 0.995, 0.9996, 0.92, 0.918), sample("spleen_3_z021", 0.998, 0.9999, 0.9, 0.904, iou=0.003))
    p = sr.pool([a, b], "heldout")
    assert (p["n"], p["patients"]) == (3, 2)
    assert p["mask_dice_min"] == pytest.approx(0.992) and p["margin_vs_gate"] == pytest.approx(0.002)
    assert p["abs_ddsc_max"] == pytest.approx(0.004) and p["abs_ddsc_mean"] == pytest.approx((0.002 + 0 + 0.004) / 3)
    assert p["logits_pcc_min"] == pytest.approx(0.9996)
    assert (p["iou_n"], p["iou_abs_err_max"]) == (1, pytest.approx(0.003))


@pytest.mark.parametrize("field", ["mask", "pcc", "dsc"])
def test_pooled_nan_after_a_finite_slice_is_not_dropped(sr, field):
    nan = float("nan")
    bad = {"mask": dict(mask=nan), "pcc": dict(pcc=nan), "dsc": dict(dsc=nan)}[field]
    kw = dict(mask=0.995, pcc=0.9996, dsc=0.92, ref=0.918) | bad
    p = sr.pool([result(sample("spleen_12_z064", 0.995, 0.9996, 0.92, 0.918), sample("spleen_12_z065", **kw))], "heldout")
    key = {"mask": "mask_dice_min", "pcc": "logits_pcc_min", "dsc": "abs_ddsc_max"}[field]
    assert p[key] != p[key], f"{key} = {p[key]} dropped the NaN slice"
    if field == "mask":
        assert p["margin_vs_gate"] != p["margin_vs_gate"]


def test_pooled_iou_nan_is_not_dropped(sr):
    xs = [sample("spleen_12_z064", 0.995, 0.9996, 0.92, 0.918, iou=0.003),
          sample("spleen_12_z065", 0.995, 0.9996, 0.92, 0.918, iou=float("nan"))]
    p = sr.pool([result(*xs)], "heldout")
    assert p["iou_abs_err_max"] != p["iou_abs_err_max"]


def test_e2e_test_rows_render_each_gate_with_its_verdict(sr):
    rows = [{"profile": "fast", "kind": "gate", "key": "gate.mask_dice_vs_fp32_min", "value": 0.995, "threshold": 0.99,
             "direction": "min", "passed": True},
            {"profile": "fast", "kind": "gate", "key": "heldout.mean_abs_delta_dsc", "value": 0.006, "threshold": 0.005,
             "direction": "max", "passed": False}]
    lines = "\n".join(sr.e2e_test_gate_lines(rows))
    assert "| fast | `gate.mask_dice_vs_fp32_min` | 0.995000 | min 0.99 | pass |" in lines
    assert "| fast | `heldout.mean_abs_delta_dsc` | 0.006000 | max 0.005 | **FAIL** |" in lines


@pytest.mark.parametrize("field", ["pcc", "nrmse", "delta"])
def test_gate_failures_flags_nan_like_the_device_test(sr, field):
    g = {"pcc_min": 0.99, "nrmse_max": 0.1, "delta_pcc_min": 0.98}
    row = {"stage": {"pcc": 0.999, "nrmse": 0.01}, "delta": {"pcc": 0.999}}
    (row["delta"] if field == "delta" else row["stage"])["pcc" if field == "delta" else field] = float("nan")
    assert sr.gate_failures(row, g) == [field]


def write_log(path, out, rc, body="=== 1 passed in 6602.77s (1:50:02) ===\n"):
    path.write_text(f"# q1103 job {path.stem}, code at abc (0 dirty files)\n# cmd: MEDSAM_E2E_OUT=$R/eval/sim/{out} pytest\n"
                    + body)
    if rc is not None:
        path.with_name(path.name + ".exit").write_text(f"{rc}\n")


def test_e2e_test_log_finds_the_queue_log_that_wrote_the_records(sr, tmp_path):
    jsonl = tmp_path / "e2e_test_accurate.sample.jsonl"
    write_log(tmp_path / "q1103_e2e_accurate_sample.log", jsonl.name, 0)
    write_log(tmp_path / "q1103_e2e_accurate_gate.log", "e2e_test_accurate.gate.jsonl", 0)
    assert sr.e2e_test_log(jsonl, tmp_path) == tmp_path / "q1103_e2e_accurate_sample.log"


@pytest.mark.parametrize("rc", [143, None])
def test_e2e_test_log_ignores_a_killed_or_unfinished_run(sr, tmp_path, rc):
    jsonl = tmp_path / "e2e_test_accurate.sample.jsonl"
    write_log(tmp_path / "q1103_e2e_accurate_sample.log", jsonl.name, rc)
    assert sr.e2e_test_log(jsonl, tmp_path) is None


def test_e2e_test_log_keeps_the_fin1027_log_first(sr, tmp_path):
    jsonl = tmp_path / "e2e_test_fast.gate.jsonl"
    write_log(tmp_path / "fin1027_e2e_test_fast.gate.log", jsonl.name, 0)
    write_log(tmp_path / "fin1027_e2e_test_fast.gate_iougate.log", jsonl.name, 0)
    assert sr.e2e_test_log(jsonl, tmp_path) == tmp_path / "fin1027_e2e_test_fast.gate.log"


@pytest.mark.parametrize("cmd", ["MEDSAM_E2E_OUT=$R/eval/sim/e2e_test_accurate.sample.jsonl.bak pytest",
                                 "cat $R/eval/sim/e2e_test_accurate.sample.jsonl"])
def test_e2e_test_log_needs_the_file_as_the_out_value(sr, tmp_path, cmd):
    jsonl = tmp_path / "e2e_test_accurate.sample.jsonl"
    log = tmp_path / "q1103_other.log"
    log.write_text(f"# q1103 job other, code at abc (0 dirty files)\n# cmd: {cmd}\n=== 1 passed in 1.00s ===\n")
    log.with_name(log.name + ".exit").write_text("0\n")
    assert sr.e2e_test_log(jsonl, tmp_path) is None
