"""Accuracy check v2 on a second fresh held-out sample, as pre-registered in docs/PREREG_FRESH2_2026-12-25.md.

The frozen v2 rule (`tt_med_common.gates_v2`, tt-med docs/GATES_V2_PREREG.md) and the port's own v2 code path
(`cleanroom_v2_port`: `MedSAM.__call__`, its references and its metrics) are used unchanged. This file adds only the
sample, its splits and the pre-registered verdict of the changed profiles (fast encoder, fp32 decoder activations).

    python code/scripts/v2_fresh2.py pool                      # the held-out slice pool from the labels (any host)
    python code/scripts/v2_fresh2.py select [--write]          # the sample from the rule and the committed pool
    python code/scripts/v2_fresh2.py refs                      # fp32 + bf16 CPU references, canonical env, clean HEAD
    python code/scripts/v2_fresh2.py device --tree T --tag G   # device outputs of the port tree T, under ~/.p150.lock
    python code/scripts/v2_fresh2.py score                     # every row, the verdict, results.json

Tags: `fast_0.1.0` and `accurate_0.1.0` from the base tree (12678ed, the v0.1.0 profiles), `fast` and `accurate` from
this tree, whose code/ must equal CODE_COMMIT's but for this script and its test. All four are scored. Nothing is
overwritten: refs, each device tag and the score refuse to run when their output exists. Tensors go to eval/cache/ (not committed); the sample and the manifest are committed under eval/v2/.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAME = "fresh2-2026-12-25"
PREREG = ROOT / "docs" / "PREREG_FRESH2_2026-12-25.md"
SAMPLE_JSON = ROOT / "eval" / "v2" / NAME / "sample.json"
MANIFEST = ROOT / "eval" / "v2" / NAME / "reference_manifest.v2.json"
CACHE = ROOT / "eval" / "cache" / f"v2-{NAME}"
EVIDENCE = ROOT / "packaging" / "evidence" / "p150" / "wavefive-r7-9700x" / f"prereg-{NAME}"
METRICS_JSON = ROOT / "eval" / "gates_v2.metrics.json"
BASE = "12678ed5a4edceea34db23d3afad953f6a9e5534"   # dev main before the change: the v0.1.0 profiles
CODE_COMMIT = "6767dea0890cfdcb32335c847032b64215f28822"   # the change under test (PREREG section 2)
HARNESS = ("code/scripts/v2_fresh2.py", "code/tt_medsam/tests/test_v2_fresh2.py")   # the only code/ files it may differ by
N = 8          # slices, from 8 patients; 4 splits of 2 slices, like the frozen gate and heldout splits
BUFFER = 2     # a pool slice within this many slices of a used slice of the same patient is not eligible
TAGS = {"fast_0.1.0": ("base", "fast"), "accurate_0.1.0": ("base", "accurate"),
        "fast": ("head", "fast"), "accurate": ("head", "accurate")}
SCORED = tuple(TAGS)
NEW_OF = {"fast": "fast_0.1.0", "accurate": "accurate_0.1.0"}
# The 8 slices of the first fresh sample (branch fix/medsam-p150-precision, commit 970c950,
# eval/v2/fresh-2026-12-25/sample.json), scored on 2026-12-24 and used again for the 2026-12-25 diagnosis.
PRIOR_FRESH = ("spleen_12_z126", "spleen_62_z070", "spleen_26_z004", "spleen_20_z085", "spleen_6_z102",
               "spleen_13_z064", "spleen_63_z032", "spleen_19_z025")
FAILED_FAMILY = ("mask_dice_vs_fp32", "mask_dice_vs_fp32_min")   # the metric of the 3 FAIL rows on record
OUTPUTS = ("logits", "iou", "mask")


def splits() -> dict:
    return json.loads((ROOT / "eval" / "splits.json").read_text())


def id_sha256(slice_id: str) -> str:
    return hashlib.sha256(slice_id.encode()).hexdigest()


def used_slices() -> list[dict]:
    """Every slice any earlier run used: both 100-slice samples of eval/splits.json (the shipped sample, the v2 gate
    and heldout slices, the root-cause and arena development slices, every ttsim and targeted device slice) and the
    8 slices of the first fresh sample."""
    sp = splits()
    used = [{"case": s["case"], "z": s["z"]} for name in ("gate", "heldout") for s in sp[name]["samples"]]
    return used + [{"case": i.rsplit("_z", 1)[0], "z": int(i.rsplit("_z", 1)[1])} for i in PRIOR_FRESH]


def compute_pool(root: Path | None = None) -> list[dict]:
    """The held-out pool of make_splits.py: every slice of a held-out patient with spleen after the upstream label
    filtering, in its order. Checks the label files against eval/splits.json and the pool size."""
    import numpy as np

    from tt_medsam.data.msd_spleen import DEFAULT_ROOT, load_label
    from tt_medsam.weights import sha256_file

    root = root or DEFAULT_ROOT
    sp = splits()
    pool = []
    for case in sp["heldout"]["cases"]:
        if sha256_file(root / "labelsTr" / f"{case}.nii.gz") != sp["label_sha256"][case]:
            sys.exit(f"{case}: label file differs from eval/splits.json")
        label, _ = load_label(case, root)
        for z in np.flatnonzero(label.reshape(label.shape[0], -1).any(axis=1)):
            pool.append({"id": f"{case}_z{int(z):03d}", "case": case, "z": int(z),
                         "label_px": int((label[int(z)] > 0).sum())})
    if len(pool) != sp["heldout"]["pool_size"]:
        sys.exit(f"pool has {len(pool)} slices, eval/splits.json says {sp['heldout']['pool_size']}")
    return pool


def select(pool: list[dict]) -> dict:
    """The fresh sample by the pre-registered rule, from the pool and committed files only (no image bytes)."""
    sp = splits()
    held = set(sp["heldout"]["cases"])
    if {p["case"] for p in pool} - held or len(pool) != sp["heldout"]["pool_size"]:
        sys.exit("the pool is not the held-out pool of eval/splits.json")
    used = used_slices()
    used_z = defaultdict(list)
    for s in used:
        used_z[s["case"]].append(s["z"])
    eligible = [p for p in pool if all(abs(p["z"] - z) > BUFFER for z in used_z.get(p["case"], ()))]
    taken, seen = [], set()
    for p in sorted(eligible, key=lambda p: id_sha256(p["id"])):
        if p["case"] in seen:
            continue
        seen.add(p["case"])
        taken.append({**p, "id_sha256": id_sha256(p["id"])})
        if len(taken) == N:
            break
    if len(taken) != N:
        sys.exit(f"only {len(taken)} patients have an eligible slice")
    return {"name": NAME, "pool_rule": "make_splits.py: held-out patients, slices with spleen after label filtering",
            "pool_size": len(pool), "used": len(used), "used_heldout": sum(s["case"] in held for s in used),
            "buffer": BUFFER, "eligible": len(eligible),
            "eligible_patients": len({p["case"] for p in eligible}),
            "slices": taken, "groups": {f"fresh{k}": [2 * k, 2 * k + 1] for k in range(N // 2)}, "pool": pool}


def _git(tree: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=tree, text=True).strip()


def _clean_head(tree: Path) -> str:
    if _git(tree, "status", "--porcelain", "--untracked-files=no"):
        sys.exit(f"{tree}: uncommitted changes; the run records the commit")
    return _git(tree, "rev-parse", "HEAD")


def _code_under_test(tree: Path) -> str:
    """The commit of `tree`, which must be clean and whose code/ must equal CODE_COMMIT's but for this harness."""
    commit = _clean_head(tree)
    if _git(tree, "status", "--porcelain", "--untracked-files=all", "--", "code"):
        sys.exit(f"{tree}: untracked files under code/ could change what is imported")
    changed = set(_git(tree, "diff", "--name-only", CODE_COMMIT, "HEAD", "--", "code").split())
    if not changed <= set(HARNESS):
        sys.exit(f"{tree}: code/ differs from the pre-registered {CODE_COMMIT[:7]} in {sorted(changed - set(HARNESS))}")
    return commit


def _committed(path: Path) -> None:
    rel = path.relative_to(ROOT).as_posix()
    if subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True).returncode \
            or _git(ROOT, "status", "--porcelain", "--", rel):
        sys.exit(f"{rel} is not committed, or differs from the commit")


def _import_port(tree: Path):
    """cleanroom_v2_port of `tree`, with its package first on sys.path."""
    sys.path[:0] = [str(tree / "code"), str(tree / "code" / "scripts")]
    import cleanroom_v2_port as port

    assert Path(port.__file__).resolve().is_relative_to(tree.resolve()), port.__file__
    return port


def _doc(check_labels: bool = False) -> dict:
    doc = json.loads(SAMPLE_JSON.read_text())
    again = select(doc["pool"])
    if any(doc[k] != again[k] for k in ("slices", "groups", "eligible", "used")):
        sys.exit("the committed sample file does not match the rule")
    if check_labels and compute_pool() != doc["pool"]:
        sys.exit("the held-out pool from the labels differs from the committed sample file")
    return doc


def item(port, case_id: str, z: int, load_case=None):
    """One slice as `cleanroom_v2_port.load_split` makes a gate or heldout item: the label's box, at input size."""
    from tt_medsam.host.preprocess import box_1024_from_mask

    if load_case is None:
        from tt_medsam.data.msd_spleen import load_case
    case = load_case(case_id)
    image, gt = case.image_u8[z], case.label[z] > 0
    h, w = gt.shape
    b = box_1024_from_mask(gt)
    box = (float(b[0]) * w / 1024, float(b[1]) * h / 1024, float(b[2]) * w / 1024, float(b[3]) * h / 1024)
    return port.Item(f"{case_id}_z{z:03d}", image, (box,), gt)


def _split(port, doc: dict):
    items = tuple(item(port, s["case"], s["z"]) for s in doc["slices"])
    if any(i.id != s["id"] or int(i.gt.sum()) != s["label_px"] for i, s in zip(items, doc["slices"])):
        sys.exit("a slice's label differs from the sample file")
    return port.Split(NAME, items)


def _save(path: Path, outs: dict) -> None:
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().float().contiguous() for k, v in outs.items()}, str(path))


def _flat(outs: dict):
    import torch

    return torch.cat([outs[k].detach().float().reshape(-1) for k in sorted(outs)])


def cmd_pool(_args) -> None:
    pool = compute_pool()
    print(f"pool {len(pool)} slices of {len({p['case'] for p in pool})} patients")


def cmd_select(args) -> None:
    doc = select(compute_pool() if args.write or not SAMPLE_JSON.is_file() else json.loads(SAMPLE_JSON.read_text())["pool"])
    if args.write:
        SAMPLE_JSON.parent.mkdir(parents=True, exist_ok=True)
        SAMPLE_JSON.write_text(json.dumps(doc, indent=1) + "\n")
        print(f"wrote {SAMPLE_JSON.relative_to(ROOT)}")
    for s in doc["slices"]:
        print(f"{s['id']:16s} label {s['label_px']:6d} px  sha256(id) {s['id_sha256'][:16]}")
    print(f"pool {doc['pool_size']}, used {doc['used']} ({doc['used_heldout']} held-out), buffer {doc['buffer']}, "
          f"eligible {doc['eligible']} of {doc['eligible_patients']} patients, groups {doc['groups']}")


def cmd_refs(_args) -> None:
    import torch

    port = _import_port(ROOT)
    host = port.refmanifest.host_env()
    if host["deviations"]:
        sys.exit(f"not the canonical environment: {host['deviations']}")
    commit = _code_under_test(ROOT)
    if MANIFEST.exists() or any(CACHE.glob("ref.*")):
        sys.exit("references exist already: the first complete run is kept (PREREG section 8)")
    doc = _doc(check_labels=True)
    s = _split(port, doc)
    entries = []
    for role, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        t0 = dt.datetime.now()
        outs = port.reference(dtype)(s)
        path = CACHE / f"ref.{role}.safetensors"
        _save(path, outs)
        entries.append(port.refmanifest.entry(ROOT, path, role=role, sample="all", split=NAME, tensor=_flat(outs)))
        print(f"{role}: n={len(s.names)} {(dt.datetime.now() - t0).total_seconds():.1f}s "
              f"tensor_sha256={entries[-1]['tensor_sha256'][:16]}", flush=True)
    man = port.refmanifest.build(port.PORT, commit, entries, host)
    man["inputs"] = {NAME: s.describe()}
    man["created"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    MANIFEST.write_text(json.dumps(man, indent=1) + "\n")
    print(f"wrote {MANIFEST.relative_to(ROOT)}")


def cmd_device(args) -> None:
    tree = Path(args.tree).resolve()
    kind, profile = TAGS[args.tag]
    if kind == "base":
        commit = _clean_head(tree)
        if commit != BASE:
            sys.exit(f"tag {args.tag} needs the base tree at {BASE}, got {commit}")
    elif tree != ROOT.resolve():
        sys.exit(f"tag {args.tag} needs this tree ({ROOT})")
    else:
        commit = _code_under_test(tree)
    if not MANIFEST.is_file():
        sys.exit("no reference manifest: the references are committed before any device run")
    _committed(MANIFEST)
    path = CACHE / f"device.{args.tag}.safetensors"
    if path.exists() or path.with_suffix(".json").exists():
        sys.exit(f"{path.name} exists: the first complete run is kept; a rerun after an infrastructure fault is "
                 "recorded by hand (PREREG section 8)")
    port = _import_port(tree)
    from tt_medsam.tt.profiles import PROFILES

    assert Path(sys.modules["tt_medsam.tt.profiles"].__file__).resolve().is_relative_to(tree)
    doc = _doc(check_labels=True)
    s = _split(port, doc)
    t0 = dt.datetime.now()
    with port.device(profile) as run:
        outs = run(s)
    _save(path, outs)
    p = PROFILES[profile]
    meta = {"tag": args.tag, "tree": kind, "commit": commit, "code_tree": _git(tree, "rev-parse", "HEAD:code"),
            "manifest_sha256": port.refmanifest.file_sha256(MANIFEST),
            "profile": {part: {k: str(v) for k, v in vars(getattr(p, part)).items()} for part in ("encoder", "decoder")},
            "file_sha256": port.refmanifest.file_sha256(path),
            "tensor_sha256": {k: port.refmanifest.tensor_sha256(v) for k, v in outs.items()},
            "run": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "seconds": (dt.datetime.now() - t0).total_seconds()}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"device {args.tag} ({kind} {commit[:7]}, {profile}): {meta['seconds']:.1f}s", flush=True)


def take(outs: dict, idx: list[int]) -> dict:
    """The outputs of items idx, renumbered 0.. as the port's metrics expect."""
    return {f"{j}.{x}": outs[f"{i}.{x}"] for j, i in enumerate(idx) for x in OUTPUTS}


def splits_of(port, doc: dict, s) -> list[tuple]:
    """(split name, item indexes, metric kind): the 2-slice groups, then every slice as a 1-slice split."""
    out = [(g, idx, "heldout") for g, idx in doc["groups"].items()]
    out += [(f"one:{s.items[i].id}", [i], "sample") for i in range(len(s.items))]
    return out


def rows_of(port, doc: dict, s, dev: dict, ref: dict, bf16: dict, fp32_ref, bf16_ref, overrides: dict, tag: str):
    """Every pre-registered row of one tag."""
    out = []
    for name, idx, kind in splits_of(port, doc, s):
        sub = port.Split(kind, tuple(s.items[i] for i in idx))
        m_dev, m_bf = port.metrics(take(dev, idx), take(ref, idx), sub), port.metrics(take(bf16, idx), take(ref, idx), sub)
        for metric in port.METRICS[kind]:
            row = port.gates_v2.Row(f"{tag}:{name}.{metric}", metric, m_dev[metric], m_bf[metric], fp32_ref, bf16_ref)
            r = port.gates_v2.evaluate(row, overrides)
            out.append({"key": r.key, "tag": tag, "split": name, "slices": [s.items[i].id for i in idx],
                        "metric": metric, "type": r.type, "device": row.device, "ref_bf16": row.ref_bf16,
                        "d_device": r.d_device, "e_ref": r.e_ref, "bound": r.bound,
                        "d_over_bound": None if not r.bound or r.d_device is None else r.d_device / r.bound,
                        "verdict": r.verdict, "reason": r.reason})
    return out


def verdict(g, rows: list[dict]) -> dict:
    """The pre-registered verdict of H (docs/PREREG_FRESH2_2026-12-25.md section 7)."""
    by = {(r["tag"], r["split"], r["metric"]): r for r in rows}
    keys = sorted({(sp, m) for _, sp, m in by})
    bad_ref = [r["key"] for r in rows if r["verdict"] in (g.INCONCLUSIVE, g.NO_DATA)]
    p1 = [by[("fast", sp, m)]["key"] for sp, m in keys if by[("fast", sp, m)]["verdict"] != g.PASS]
    p2 = [by[("accurate", sp, m)]["key"] for sp, m in keys if by[("accurate", sp, m)]["verdict"] != g.PASS]
    p3 = [f"{new}:{sp}.{m}" for new, old in NEW_OF.items() for sp, m in keys
          if by[(old, sp, m)]["verdict"] == g.PASS and by[(new, sp, m)]["verdict"] == g.FAIL]
    power = [by[("fast_0.1.0", sp, m)]["key"] for sp, m in keys
             if m in FAILED_FAMILY and by[("fast_0.1.0", sp, m)]["verdict"] == g.FAIL]
    if bad_ref:
        v = g.INCONCLUSIVE
    elif p1 or p2 or p3:
        v = g.FAIL
    elif not power:
        v = g.INCONCLUSIVE
    else:
        v = g.PASS
    per_tag = {t: g.port_verdict([g.Result(r["key"], r["verdict"], r["type"], None, None, None, "")
                                  for r in rows if r["tag"] == t]) for t in SCORED}
    counts = {t: {x: sum(r["verdict"] == x and r["tag"] == t for r in rows) for x in (g.PASS, g.FAIL)} for t in SCORED}
    return {"verdict": v, "P1_new_fast_rows_not_pass": p1, "P2_new_accurate_rows_not_pass": p2,
            "P3_pass_to_fail": p3, "power_old_fast_mask_dice_fails": power, "rows_inconclusive_or_no_data": bad_ref,
            "v2_verdict_per_tag": per_tag, "counts_per_tag": counts}


def cmd_score(_args) -> None:
    from safetensors.torch import load_file

    port = _import_port(ROOT)
    _code_under_test(ROOT)
    _committed(MANIFEST)
    if METRICS_JSON.exists():
        sys.exit(f"{METRICS_JSON.relative_to(ROOT)} exists: the pre-registration scores without a metric-type override")
    doc = _doc(check_labels=True)
    s = _split(port, doc)
    man = json.loads(MANIFEST.read_text())
    problems = port.refmanifest.verify(man, ROOT)
    fp32_ref = port.refmanifest.ref_for(man, ROOT, role="fp32", sample="all", split=NAME)
    bf16_ref = port.refmanifest.ref_for(man, ROOT, role="bf16", sample="all", split=NAME)
    ref, bf16 = load_file(str(CACHE / "ref.fp32.safetensors")), load_file(str(CACHE / "ref.bf16.safetensors"))
    overrides = {}
    metas = {t: json.loads((CACHE / f"device.{t}.json").read_text()) for t in TAGS}
    for t, m in metas.items():
        if port.refmanifest.file_sha256(CACHE / f"device.{t}.safetensors") != m["file_sha256"]:
            sys.exit(f"device.{t}: file changed since the run")
        if m["manifest_sha256"] != port.refmanifest.file_sha256(MANIFEST):
            sys.exit(f"device.{t}: ran against another reference manifest")
    heads = {m["code_tree"] for t, m in metas.items() if TAGS[t][0] == "head"}
    if heads != {_git(ROOT, "rev-parse", "HEAD:code")}:
        sys.exit(f"the head runs used code trees {heads}, this tree is {_git(ROOT, 'rev-parse', 'HEAD:code')}")
    rows = []
    for t in SCORED:
        rows += rows_of(port, doc, s, load_file(str(CACHE / f"device.{t}.safetensors")), ref, bf16, fp32_ref, bf16_ref,
                        overrides, t)
    result = {"schema": "medsam-p150/v2-fresh-result/v1", "prereg": PREREG.relative_to(ROOT).as_posix(),
              "prereg_sha256": hashlib.sha256(PREREG.read_bytes()).hexdigest(),
              "sample": {"path": SAMPLE_JSON.relative_to(ROOT).as_posix(),
                         "sha256": port.refmanifest.file_sha256(SAMPLE_JSON)},
              "slices": [{k: v for k, v in x.items() if k != "id_sha256"} for x in doc["slices"]],
              "port_commit": _git(ROOT, "rev-parse", "HEAD"), "code_tree": _git(ROOT, "rev-parse", "HEAD:code"),
              "base_commit": BASE, "K": port.gates_v2.K, "floors": port.gates_v2.FLOORS, "overrides": overrides,
              "manifest": {"path": MANIFEST.relative_to(ROOT).as_posix(),
                           "sha256": port.refmanifest.file_sha256(MANIFEST), "problems": problems,
                           "port_commit": man["port_commit"]},
              "device_runs": metas, "scored": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
              "accurate_outputs_changed": metas["accurate"]["tensor_sha256"] != metas["accurate_0.1.0"]["tensor_sha256"],
              **verdict(port.gates_v2, rows), "rows": rows}
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    if (EVIDENCE / "results.json").exists():
        sys.exit("results.json exists: the first score is the result")
    (EVIDENCE / "results.json").write_text(json.dumps(result, indent=1) + "\n")
    print(f"verdict {result['verdict']}; v2 per tag {result['v2_verdict_per_tag']}; counts {result['counts_per_tag']}")
    for k in ("P1_new_fast_rows_not_pass", "P2_new_accurate_rows_not_pass", "P3_pass_to_fail",
              "power_old_fast_mask_dice_fails", "rows_inconclusive_or_no_data", "accurate_outputs_changed"):
        print(f"  {k}: {result[k]}")
    for r in rows:
        q = "" if r["d_over_bound"] is None else f" ({r['d_over_bound']:.2f} of bound)"
        print(f"  {r['verdict']:5s} {r['key']}: {r['reason']}{q}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pool").set_defaults(fn=cmd_pool)
    s = sub.add_parser("select")
    s.add_argument("--write", action="store_true")
    s.set_defaults(fn=cmd_select)
    sub.add_parser("refs").set_defaults(fn=cmd_refs)
    d = sub.add_parser("device")
    d.add_argument("--tree", required=True)
    d.add_argument("--tag", required=True, choices=sorted(TAGS))
    d.set_defaults(fn=cmd_device)
    sub.add_parser("score").set_defaults(fn=cmd_score)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
