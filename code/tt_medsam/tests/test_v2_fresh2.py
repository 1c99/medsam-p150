"""The second fresh held-out sample of docs/PREREG_FRESH2_2026-12-25.md (code/scripts/v2_fresh2.py): the committed
sample follows the rule and uses no slice that an earlier run used, an item is the one cleanroom_v2_port.load_split
makes, and the pre-registered verdict combines the rows as written."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "scripts"))
port = pytest.importorskip("cleanroom_v2_port")
fresh = pytest.importorskip("v2_fresh2")


def _doc():
    return json.loads(fresh.SAMPLE_JSON.read_text())


def test_committed_sample_follows_the_rule():
    doc = fresh._doc()
    assert len(doc["slices"]) == fresh.N and doc["pool_size"] == fresh.splits()["heldout"]["pool_size"]
    assert sorted(i for g in doc["groups"].values() for i in g) == list(range(fresh.N))


def test_no_sampled_slice_was_used_before():
    sp, doc = fresh.splits(), _doc()
    used = fresh.used_slices()
    held = set(sp["heldout"]["cases"])
    for s in doc["slices"]:
        assert s["case"] in held
        assert all(abs(s["z"] - u["z"]) > fresh.BUFFER for u in used if u["case"] == s["case"]), s["id"]
    assert len({s["case"] for s in doc["slices"]}) == fresh.N


def test_the_rule_takes_the_lowest_sha256_per_patient():
    doc = _doc()
    first = {}
    used = fresh.used_slices()
    for p in sorted(doc["pool"], key=lambda p: fresh.id_sha256(p["id"])):
        if all(abs(p["z"] - u["z"]) > fresh.BUFFER for u in used if u["case"] == p["case"]):
            first.setdefault(p["case"], p["id"])
    ranked = sorted(first.values(), key=fresh.id_sha256)[: fresh.N]
    assert [s["id"] for s in doc["slices"]] == ranked


def test_an_item_is_the_one_load_split_makes(monkeypatch):
    from tt_medsam.data import msd_spleen

    label = np.zeros((40, 96, 80), np.uint8)
    label[26:28, 30:50, 20:41] = 1
    image = (np.arange(40 * 96 * 80) % 251).astype(np.uint8).reshape(40, 96, 80)
    monkeypatch.setattr(msd_spleen, "load_case", lambda _: SimpleNamespace(image_u8=image, label=label))
    ref = port.load_split("gate").items[0]
    assert ref.id == "spleen_10_z026"
    got = fresh.item(port, "spleen_10", 26)
    assert got.id == ref.id and got.boxes == ref.boxes
    assert np.array_equal(got.image, ref.image) and np.array_equal(got.gt, ref.gt)


def test_take_renumbers_the_items():
    outs = {f"{k}.{x}": k for k in range(4) for x in fresh.OUTPUTS}
    assert fresh.take(outs, [2, 3]) == {f"{j}.{x}": j + 2 for j in range(2) for x in fresh.OUTPUTS}


def test_the_first_fresh_sample_is_excluded():
    used = {(u["case"], u["z"]) for u in fresh.used_slices()}
    assert all((i.rsplit("_z", 1)[0], int(i.rsplit("_z", 1)[1])) in used for i in fresh.PRIOR_FRESH)
    assert not {s["id"] for s in _doc()["slices"]} & set(fresh.PRIOR_FRESH)


def _rows(verdicts):
    """Rows for tags x (split, metric) from {(tag, split, metric): verdict}."""
    return [{"key": f"{t}:{s}.{m}", "tag": t, "split": s, "metric": m, "type": "agreement", "verdict": v}
            for (t, s, m), v in verdicts.items()]


def _case(old_fast_mask="FAIL", fast=("PASS", "PASS"), acc=("PASS", "PASS"), old_acc=("PASS", "PASS"), old_iou="PASS"):
    """One split with a mask-Dice and an iou_pred row per tag: (mask, iou) verdicts."""
    v = {}
    for tag, (mask, iou) in (("fast_0.1.0", (old_fast_mask, old_iou)), ("fast", fast), ("accurate_0.1.0", old_acc),
                             ("accurate", acc)):
        v[(tag, "fresh0", "mask_dice_vs_fp32_min")] = mask
        v[(tag, "fresh0", "iou_pred_abs_err_vs_fp32_max")] = iou
    return _rows(v)


def test_verdict_pass_needs_every_new_row_to_pass_and_no_regression():
    g = port.gates_v2
    assert fresh.verdict(g, _case())["verdict"] == g.PASS
    assert fresh.verdict(g, _case(fast=("FAIL", "PASS")))["verdict"] == g.FAIL                      # P1
    assert fresh.verdict(g, _case(fast=("PASS", "FAIL"), old_iou="FAIL"))["verdict"] == g.FAIL      # P1, failed before too
    out = fresh.verdict(g, _case(acc=("PASS", "FAIL")))
    assert out["verdict"] == g.FAIL and out["P3_pass_to_fail"] == ["accurate:fresh0.iou_pred_abs_err_vs_fp32_max"]
    assert fresh.verdict(g, _case(acc=("PASS", "FAIL"), old_acc=("PASS", "FAIL")))["verdict"] == g.FAIL  # P2
    assert fresh.verdict(g, _case(old_fast_mask="PASS"))["verdict"] == g.INCONCLUSIVE                 # no power
    assert fresh.verdict(g, _case(fast=("PASS", g.NO_DATA)))["verdict"] == g.INCONCLUSIVE


def test_v2_verdict_per_tag_fails_on_any_row():
    g = port.gates_v2
    out = fresh.verdict(g, _case(old_iou="FAIL"))
    assert out["v2_verdict_per_tag"] == {"fast_0.1.0": g.FAIL, "accurate_0.1.0": g.PASS, "fast": g.PASS,
                                         "accurate": g.PASS}


def test_rows_cover_every_group_and_slice_and_a_reference_passes_against_itself():
    import torch

    g = port.gates_v2
    gt = np.zeros((8, 8), bool)
    gt[2:5, 2:6] = True
    items = tuple(port.Item(f"s{k}", np.zeros((8, 8), np.uint8), ((0, 0, 4, 4),), gt) for k in range(fresh.N))
    s = port.Split(fresh.NAME, items)
    gen = torch.Generator().manual_seed(0)
    ref, bf16 = {}, {}
    for k in range(fresh.N):
        ref[f"{k}.logits"] = torch.randn(1, 1, 16, 16, generator=gen)
        ref[f"{k}.iou"] = torch.rand(1, generator=gen)
        ref[f"{k}.mask"] = torch.from_numpy(gt[None].astype(np.float32))
        bf16[f"{k}.logits"] = ref[f"{k}.logits"] + 0.01
        bf16[f"{k}.iou"] = ref[f"{k}.iou"] + 0.001
        bf16[f"{k}.mask"] = ref[f"{k}.mask"]
    doc = {"groups": {f"fresh{k}": [2 * k, 2 * k + 1] for k in range(fresh.N // 2)}}
    fp32_ref, bf16_ref = g.Ref("ok", "a"), g.Ref("ok", "b")
    rows = fresh.rows_of(port, doc, s, ref, ref, bf16, fp32_ref, bf16_ref, {}, "fast")
    assert len(rows) == len(doc["groups"]) * len(port.METRICS["heldout"]) + fresh.N * len(port.METRICS["sample"])
    assert {r["verdict"] for r in rows} == {g.PASS}
    assert rows[0]["slices"] == ["s0", "s1"] and rows[-1]["slices"] == [f"s{fresh.N - 1}"]


def test_this_tree_differs_from_the_preregistered_code_only_by_the_harness():
    import subprocess

    # CODE_COMMIT is in the development history; a public clone does not hold it.
    if subprocess.run(["git", "cat-file", "-e", fresh.CODE_COMMIT + "^{commit}"], cwd=fresh.ROOT,
                      capture_output=True).returncode:
        pytest.skip("the pre-registered code commit is not in this repository's history")
    names = subprocess.check_output(["git", "diff", "--name-only", fresh.CODE_COMMIT, "HEAD", "--", "code"],
                                    cwd=fresh.ROOT, text=True).split()
    assert set(names) <= set(fresh.HARNESS)
    assert all((fresh.ROOT / h).is_file() for h in fresh.HARNESS)
