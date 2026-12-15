"""Every number in card.performance and card.limitations, computed from committed result files.

    .venv/bin/python packaging/card_numbers.py            # writes packaging/CARD_SOURCES.md and packaging/card_tables.md
    .venv/bin/python packaging/card_numbers.py --check    # fails if a sourced number is missing from the card, or a
                                                          # number in card.performance or card.limitations has no source

Not shipped (packaging/ is local).
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SOURCES: list[tuple[str, str, str]] = []  # (text in the card, file, key)
GATES = "code/tt_medsam/tests/test_pcc_device.gates.json"
P150 = "packaging/evidence/p150/wavefive-r7-9700x"  # every p150a number in the card comes from this run set
NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])")
# Protocol and structure constants quoted in the card: (text in the card, file, literal that file must contain).
CONSTANTS = [
    ("20", "code/tt_medsam/host/preprocess.py", "BBOX_SHIFT = 20"),
    ("1024", "code/tt_medsam/host/preprocess.py", "IMAGE_SIZE = 1024"),
    ("2", "code/tt_medsam/host/metrics.py", "NSD_TOLERANCE_MM = 2.0"),
    ("0.5", "code/tt_medsam/host/postprocess.py", "THRESHOLD = 0.5"),
    ("8", "code/tt_medsam/server/app.py", "8-bit (16-bit and float modes get a 400)"),
    ("12", "code/tt_medsam/reference/model.py", "depth=12,"),
    ("16", "code/tt_medsam/tests/test_e2e_device.py", "max(0.0, x0 - 16)"),
    ("0", "code/tt_medsam/reference/model.py", 'Stage(f"encoder.block{i:02d}", f"image_encoder.blocks.{i}") for i in range(12)'),
    ("11", "code/tt_medsam/reference/model.py", 'Stage(f"encoder.block{i:02d}", f"image_encoder.blocks.{i}") for i in range(12)'),
    ("1", "eval/sim/stage_pcc_fast.json", "negative.block01_weights:encoder.block00"),
    ("2", "eval/sim/stage_pcc_fast.json", "negative.zeroed_rel_pos_h:encoder.block02"),
    ("12", "SIM_RESULTS.md", "12x10 Tensix grid"),
    ("10", "SIM_RESULTS.md", "12x10 Tensix grid"),
    ("11", "eval/sim/logs/dispatch_probe.log", "PROBE dispatch=WORKER grid=11x10"),
    ("10", "eval/sim/logs/dispatch_probe.log", "PROBE dispatch=WORKER grid=11x10"),
    ("7", f"{P150}/platform.json", "AMD Ryzen 7 9700X"),
    ("15.01", f"{P150}/speed_fast_contended.log", "loadavg 15.01"),
    ("36", f"{P150}/pcc_tests.log", "1 failed, 36 passed"),
    ("1", f"{P150}/pcc_tests.log", "1 failed, 36 passed"),
    ("2", "code/tt_medsam/tests/test_e2e_device.py", 'os.environ.get("MEDSAM_E2E_LIMIT") or 2'),
    ("66", f"{P150}/prompt_encoder_drift.log", "prompt.sparse differs max_abs 9.537e-07 n_diff 66/512"),
    ("512", f"{P150}/prompt_encoder_drift.log", "prompt.sparse differs max_abs 9.537e-07 n_diff 66/512"),
    ("22512", f"{P150}/prompt_encoder_drift.log", "prompt.image_pe differs max_abs 5.960e-08 n_diff 22512/1048576"),
    ("1048576", f"{P150}/prompt_encoder_drift.log", "prompt.image_pe differs max_abs 5.960e-08 n_diff 22512/1048576"),
    ("64", f"{P150}/platform.json", '"ram_gb": 64'),
]


def rel_of(files, record) -> str:
    return next(f.relative_to(REPO).as_posix() for f in files if json.dumps(record["time"]) in f.read_text())


CARD_STAGES = ("resize", "upload", "encoder", "decoder", "api_call")


def breakdown_numbers():
    """Stage p50s of the newest host breakdown record."""
    rel = f"{P150}/p150_fast_breakdown.jsonl"
    r = [json.loads(ln) for ln in (REPO / rel).read_text().splitlines() if ln.strip()][-1]
    for stage in CARD_STAGES:
        num(r["ms"][stage]["p50"], ".1f", rel, f"newest ({r['time']}): ms.{stage}.p50")


def speed_numbers():
    """The card's speed table is code/scripts/speed_table.py --render of the committed records, verbatim."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("speed_table", REPO / "code" / "scripts" / "speed_table.py")
    st = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(st)
    files = sorted((REPO / "packaging" / "evidence" / "speed").glob("ttsim_*.jsonl")) + sorted((REPO / P150).glob("p150_*.jsonl"))
    records = [json.loads(ln) for f in files for ln in f.read_text().splitlines() if ln.strip()]
    table = st.render(records, "fast")  # the newest record per row wins, and p150 files are read after ttsim ones
    latest = {r["row"]: r for r in records if r["profile"] == "fast" and r["row"] in st.ROWS}
    for r in latest.values():
        if r["where"] == "p150":
            for n in NUMBER.findall(r["time"][:10]):
                SOURCES.append((n, rel_of(files, r), f"{r['row']}.time (run date)"))
            if "untraced_ms" in r:
                num(r["untraced_ms"]["p50"], ".1f", rel_of(files, r), f"{r['row']}.untraced_ms.p50")
    rel = ", ".join(f.relative_to(REPO).as_posix() for f in files) or "no records"
    for line in table.splitlines():
        SOURCES.append((line, rel, "speed_table.py --render (fast)"))
        for n in NUMBER.findall(line):
            SOURCES.append((n, rel, "speed_table.py --render (fast)"))


def load(rel):
    return json.loads((REPO / rel).read_text())


def num(value, fmt, rel, key):
    text = format(value, fmt)
    SOURCES.append((text, rel, key))
    return text


def per_sample(rel, split):
    """Sample rows by id; rel may be a glob over several runs of one backend (each id once, first file in sorted order)."""
    rows = {}
    for f in sorted(REPO.glob(rel)):
        for s in load(f.relative_to(REPO))["splits"][split]["samples"]:
            rows.setdefault(s["id"], s)
    return rows


def patients(samples):
    return len({i.rsplit("_z", 1)[0] for i in samples})


# (split label, profile) -> (committed ttsim eval run, or a glob of runs pooled per slice; split key)
RUNS = {
    ("gate", "fast"): ("eval/results_fast_tt.json", "gate"),
    ("held-out", "fast"): ("eval/results_fast_tt_heldout*.json", "heldout"),
    ("held-out", "accurate"): ("eval/results_accurate_tt_heldout*.json", "heldout"),
}


def task_rows():
    fp32 = {**per_sample("eval/results_fp32_cpu.json", "gate"), **per_sample("eval/results_fp32_cpu.json", "heldout")}
    runs = RUNS
    rows = []
    for metric, key in (("DSC vs ground truth", "dsc"), ("NSD at 2 mm vs ground truth", "nsd")):
        for (split, profile), (rel, s) in runs.items():
            samples = per_sample(rel, s)
            tt = np.mean([v[key] for v in samples.values()])
            ref = np.mean([fp32[i][key] for i in samples])
            delta = np.mean([abs(v[key] - fp32[i][key]) for i, v in samples.items()])
            k = f"splits.{s}.samples[*].{key} vs eval/results_fp32_cpu.json same ids"
            cell = f"{num(tt, '.4f', rel, k)} (\\|Δ\\| {num(delta, '.4f', rel, k + ' (mean |delta|)')})"
            rows.append((metric, split, profile, cell, num(ref, ".4f", "eval/results_fp32_cpu.json", f"{key} of {sorted(samples)}"),
                         num(len(samples), "d", rel, f"N = len(splits.{s}.samples)")))
        e = load("eval/sim/e2e_accurate_spleen_10_z026.json")["task"]
        rel = "eval/sim/e2e_accurate_spleen_10_z026.json"
        if key == "dsc":
            tt, ref = e["dsc_gt_tt"], e["dsc_gt_fp32"]
        else:
            tt, ref = e["nsd_gt_tt"], e["nsd_gt_fp32_manifest"]
        cell = f"{num(tt, '.4f', rel, f'task.{key}_gt_tt')} (\\|Δ\\| {num(abs(tt - ref), '.4f', rel, f'task.{key}_gt_tt - fp32')})"
        rows.append((metric, "gate", "accurate", cell, num(ref, ".4f", rel, f"task.{key}_gt_fp32"), 1))
    for (split, profile), (rel, s) in runs.items():
        samples = per_sample(rel, s).values()
        rows.append(("Mask Dice vs fp32 CPU mask, minimum", split, profile,
                     num(min(x["vs_fp32"]["mask_dsc"] for x in samples), ".4f", rel, f"min of splits.{s}.samples[*].vs_fp32.mask_dsc"),
                     "1", len(samples)))
        rows.append(("Low-res logits PCC vs fp32 CPU, minimum", split, profile,
                     num(min(x["vs_fp32"]["logits_pcc"] for x in samples), ".5f", rel,
                         f"min of splits.{s}.samples[*].vs_fp32.logits_pcc"), "1", len(samples)))
    e = load("eval/sim/e2e_accurate_spleen_10_z026.json")
    rel = "eval/sim/e2e_accurate_spleen_10_z026.json"
    rows.append(("Mask Dice vs fp32 CPU mask, minimum", "gate", "accurate",
                 num(e["task"]["mask_dice_tt_vs_fp32"], ".4f", rel, "task.mask_dice_tt_vs_fp32"), "1", 1))
    rows.append(("Low-res logits PCC vs fp32 CPU, minimum", "gate", "accurate",
                 num(e["stages"]["decoder.low_res_logits"]["pcc"], ".5f", rel, "stages.decoder.low_res_logits.pcc"), "1", 1))
    order = {"DSC ": 0, "NSD ": 1, "Mask": 2, "Low-": 3}
    rows.sort(key=lambda r: (order[r[0][:4]], r[1] != "gate", r[2] != "fast"))
    out = []
    for metric, split, profile, cell, ref, n in rows:
        fast, acc = (cell, "–") if profile == "fast" else ("–", cell)
        out.append(f"| {metric}, MSD Spleen | {split} | {fast} | {acc} | {ref} | {n} |")
    fp = load("eval/results_fp32_cpu.json")["splits"]
    for s, label in (("gate", "gate"), ("heldout", "held-out")):
        for key, name in (("dsc", "DSC vs ground truth"), ("nsd", "NSD at 2 mm vs ground truth")):
            out.append(f"| {name}, MSD Spleen, full split | {label} | – | – | "
                       f"{num(fp[s][key]['mean'], '.4f', 'eval/results_fp32_cpu.json', f'splits.{s}.{key}.mean')} | "
                       f"{num(fp[s]['n'], 'd', 'eval/results_fp32_cpu.json', f'splits.{s}.n')} |")
    return out


def sample_rows():
    out = []
    for profile in ("fast", "accurate"):
        rel = f"packaging/evidence/sim_tt.{profile}/quickstart.json"
        if not (REPO / rel).is_file():
            continue
        a = load(rel)["vs_fp32_reference"]
        cell = num(a["mask_dice_vs_fp32"], ".4f", rel, "vs_fp32_reference.mask_dice_vs_fp32")
        if profile == "fast":  # quoted under the example image in card.usage
            num(a["pixels_flipped"], "d", rel, "vs_fp32_reference.pixels_flipped (card.usage)")
        fast, acc = (cell, "–") if profile == "fast" else ("–", cell)
        out.append(f"| Mask Dice vs fp32 CPU mask, shipped sample, through the Python API | sample | {fast} | {acc} | 1 | 1 |")
    return out


STAGES = [("encoder.patch_embed", ["encoder.patch_embed"]),
          ("encoder blocks 0-11 (minimum over the 12)", [f"encoder.block{i:02d}" for i in range(12)]),
          ("encoder.neck", ["encoder.neck"]),
          ("decoder.transformer (tokens, image; minimum)", ["decoder.transformer.tokens", "decoder.transformer.image"]),
          ("decoder.upscaled", ["decoder.upscaled"]),
          ("decoder.iou_head", ["decoder.iou_head"]),
          ("decoder.low_res_logits", ["decoder.low_res_logits"])]


def pcc_rows(where):
    """One per-stage table: ttsim (eval/sim) or p150 (the p150a run set)."""
    gates = load(GATES)["gates"]
    out = []
    files = {p: f"eval/sim/stage_pcc_{p}.json" if where == "ttsim" else f"{P150}/stage_pcc_{p}.p150.json"
             for p in ("fast", "accurate")}
    data = {p: load(rel) for p, rel in files.items()}
    for label, keys in STAGES:
        g = {p: min(gates[p][k]["pcc_min"] for k in keys) for p in ("fast", "accurate")}
        assert g["fast"] == g["accurate"], (label, g)
        g = num(g["fast"], "g", GATES, f"gates.{{fast,accurate}}.{keys[0]}..{keys[-1]}.pcc_min")
        cells = []
        for p, rel in files.items():
            v = min(data[p][s][k]["stage"]["pcc"] for s in data[p] for k in keys)
            cells.append(num(v, ".6f", rel, f"min over samples of {keys[0]}..{keys[-1]} stage.pcc"))
        out.append(f"| {label} | {g} | {cells[0]} | {cells[1]} | fast {len(data['fast'])}, accurate {len(data['accurate'])} |")
    return out


def negatives():
    parts = []
    for w in ("p150", "ttsim"):
        for p in ("fast", "accurate"):
            rel = f"eval/sim/stage_pcc_{p}.json" if w == "ttsim" else f"{P150}/stage_pcc_{p}.p150.json"
            d = load(rel)["spleen_10_z026"]
            wt = d["negative.block01_weights:encoder.block00"]["stage"]["pcc"]
            r = d["negative.zeroed_rel_pos_h:encoder.block02"]["delta"]["pcc"]
            num(load(GATES)["gates"][p]["encoder.block02"]["delta_pcc_min"], "g", GATES, f"gates.{p}.encoder.block02.delta_pcc_min")
            parts.append((w, p, num(wt, ".3f", rel, "spleen_10_z026.negative.block01_weights:encoder.block00.stage.pcc"),
                          num(r, ".3f", rel, "spleen_10_z026.negative.zeroed_rel_pos_h:encoder.block02.delta.pcc")))
    return parts


def p150_eval(profile, s):
    rel = f"{P150}/results_{profile}_tt_{s}.json"
    return rel, per_sample(rel, s)


def p150_task_rows():
    """The full gate and held-out splits on the p150a, both profiles, against the committed fp32 CPU run."""
    fp32 = {**per_sample("eval/results_fp32_cpu.json", "gate"), **per_sample("eval/results_fp32_cpu.json", "heldout")}
    out = []
    for metric, key in (("DSC vs ground truth", "dsc"), ("NSD at 2 mm vs ground truth", "nsd")):
        for split, s in (("gate", "gate"), ("held-out", "heldout")):
            cells, refs = [], set()
            for profile in ("fast", "accurate"):
                rel, samples = p150_eval(profile, s)
                k = f"splits.{s}.samples[*].{key} vs eval/results_fp32_cpu.json same ids"
                tt = np.mean([v[key] for v in samples.values()])
                delta = np.mean([abs(v[key] - fp32[i][key]) for i, v in samples.items()])
                cells.append(f"{num(tt, '.4f', rel, k)} (\\|Δ\\| {num(delta, '.4f', rel, k + ' (mean |delta|)')})")
                refs.add((num(np.mean([fp32[i][key] for i in samples]), ".4f", "eval/results_fp32_cpu.json", f"{key} of the {s} ids"),
                          num(len(samples), "d", rel, f"N = len(splits.{s}.samples)")))
            assert len(refs) == 1, refs
            (ref, n), = refs
            out.append(f"| {metric}, MSD Spleen | {split} | {cells[0]} | {cells[1]} | {ref} | {n} |")
    for metric, field, fmt in (("Mask Dice vs fp32 CPU mask, minimum", "mask_dsc", ".4f"),
                               ("Low-res logits PCC vs fp32 CPU, minimum", "logits_pcc", ".5f")):
        for split, s in (("gate", "gate"), ("held-out", "heldout")):
            cells = []
            for profile in ("fast", "accurate"):
                rel, samples = p150_eval(profile, s)
                cells.append(num(min(x["vs_fp32"][field] for x in samples.values()), fmt, rel,
                                 f"min of splits.{s}.samples[*].vs_fp32.{field}"))
            out.append(f"| {metric}, MSD Spleen | {split} | {cells[0]} | {cells[1]} | 1 | {len(samples)} |")
    cells = []
    for profile in ("fast", "accurate"):
        rel = f"{P150}/e2e_device_{profile}.jsonl"
        rows = [json.loads(ln) for ln in (REPO / rel).read_text().splitlines() if ln.strip()]
        v = next(r["value"] for r in rows if r.get("key") == "sample.mask_dice_vs_fp32")
        cells.append(num(v, ".4f", rel, "kind=gate, key=sample.mask_dice_vs_fp32"))
    out.insert(0, f"| Mask Dice vs fp32 CPU mask, shipped sample, through the Python API | sample | {cells[0]} | {cells[1]} | 1 | 1 |")
    return out


def p150_numbers():
    """Precision limits over the whole p150a evaluation, the predicted IoU, and the HTTP server run."""
    out = {}
    runs = {p: [p150_eval(p, s) for s in ("gate", "heldout")] for p in ("fast", "accurate")}
    for p, rs in runs.items():
        flips = max((max(x["vs_fp32"]["pixels_flipped"] for x in smp.values()), rel) for rel, smp in rs)
        out[f"{p} max pixels flipped"] = num(flips[0], "d", flips[1], "max of splits.*.samples[*].vs_fp32.pixels_flipped")
        dd = max((max(abs(x["dsc"] - x["vs_fp32"]["dsc_ref"]) for x in smp.values()), rel) for rel, smp in rs)
        out[f"{p} max abs ddsc"] = num(dd[0], ".4f", dd[1], "max of abs(splits.*.samples[*].dsc - vs_fp32.dsc_ref)")
        iou = max((max(x["vs_fp32"]["iou_abs_err"] for x in smp.values()), rel) for rel, smp in rs)
        out[f"{p} max iou err"] = num(iou[0], ".4f", iou[1], "max of splits.*.samples[*].vs_fp32.iou_abs_err")
        rel = f"{P150}/server_{p}.smoke.json"
        r = load(rel)
        assert r["pass"] and r["backend"] == "tt" and r["profile"] == p, rel
        assert not load(f"{P150}/server_{p}.info.json")["simulator"], rel
        out[f"server {p} boxes"] = num(len(r["boxes"]), "d", rel, "len(boxes)")
        out[f"server {p} box 0 dice"] = num(r["mask_dice_vs_fp32"], ".4f", rel, "mask_dice_vs_fp32 (box 0)")
        for k, v in r["limits"].items():
            out[f"server {p} {k}"] = num(v, "d", rel, f"limits.{k}")
    rel, smp = p150_eval("fast", "gate")
    worst = min(smp.values(), key=lambda x: x["vs_fp32"]["mask_dsc"])
    out["fast gate min dice gt px"] = num(worst["gt_px"], "d", rel, f"{worst['id']}.gt_px (lowest vs_fp32.mask_dsc)")
    e2e_gates = "code/tt_medsam/tests/test_e2e_device.gates.json"
    thr = load(e2e_gates)["gates"]["gate.mask_dice_vs_fp32_min"]["threshold"]
    out["frozen mask dice gate"] = num(thr, ".2f", e2e_gates, "gates.gate.mask_dice_vs_fp32_min.threshold")
    out["fast gate slices below it"] = num(sum(x["vs_fp32"]["mask_dsc"] < thr for x in smp.values()), "d", rel,
                                           "count of splits.gate.samples[*].vs_fp32.mask_dsc below that threshold")
    speed_rel = f"{P150}/p150_fast.jsonl"
    recs = [json.loads(ln) for ln in (REPO / speed_rel).read_text().splitlines() if ln.strip()]
    for row in ("python_call", "served_predict"):
        first = min((r for r in recs if r["row"] == row), key=lambda r: r["time"])
        out[f"first run {row}"] = num(first["ms"]["p50"], ".1f", speed_rel, f"{row}.ms.p50 (first run, {first['time']})")
    out["slices per profile"] = num(sum(len(smp) for _, smp in runs["fast"]), "d", f"{P150}/results_fast_tt_*.json",
                                    "len(splits.gate.samples) + len(splits.heldout.samples)")
    return out


def coverage_numbers():
    """Patients behind the ttsim device rows, and the looser box on the p150a."""
    out = {}
    for (split, profile), (rel, s) in RUNS.items():
        out[f"{split} {profile} patients"] = num(patients(per_sample(rel, s)), "d", rel, f"distinct cases of splits.{s}.samples[*].id")
    for p, key in (("fast", "sample box 1 dice"), ("accurate", "accurate sample box 1 dice")):
        rel = f"{P150}/e2e_device_{p}.jsonl"
        box = [r for line in (REPO / rel).read_text().splitlines() if line.strip()
               if (r := json.loads(line))["kind"] == "sample_box" and r["box"] == 1]
        out[key] = num(box[0]["mask_dice_vs_fp32"], ".4f", rel, "kind=sample_box, box=1: mask_dice_vs_fp32")
    return out


def chained_numbers():
    """The full chained encoder (no golden re-feeding), one sample per profile: below the isolated per-block gate."""
    for p in ("fast", "accurate"):
        rel = f"eval/sim/e2e_{p}_spleen_10_z026.json"
        stages = load(rel)["stages"]
        num(min(stages[f"encoder.block{i:02d}"]["pcc"] for i in range(12)), ".6f", rel,
            "min over stages.encoder.block00..block11.pcc (chained)")
        num(stages["encoder.neck"]["pcc"], ".6f", rel, "stages.encoder.neck.pcc (chained)")


def context_numbers():
    splits = load("eval/splits.json")
    for s in ("gate", "heldout"):
        num(len(splits[s]["cases"]), "d", "eval/splits.json", f"len({s}.cases) (patients)")
        num(len(splits[s]["samples"]), "d", "eval/splits.json", f"len({s}.samples) (slices)")
    plan = (REPO / "PORTING_PLAN.md").read_text()
    enc, dec = map(float, re.search(r"encoder ([\d.]+) GFLOP .*?decoder ([\d.]+) GFLOP", plan).groups())
    num(100 * enc / (enc + dec), ".1f", "PORTING_PLAN.md", f"encoder share of FLOPs, 100 * {enc:g} / ({enc:g} + {dec:g}) GFLOP")


def check_card() -> int:
    import yaml

    card = yaml.safe_load((REPO / "tt-model.yaml").read_text())["card"]
    text = (card["performance"] or "") + (card["limitations"] or "") + (card["usage"] or "")
    missing = sorted({t for t, _, _ in SOURCES if t not in text})
    bad_const = [(t, f, lit) for t, f, lit in CONSTANTS if lit not in (REPO / f).read_text()]
    sourced = {t for t, _, _ in SOURCES}
    unsourced = sorted(set(NUMBER.findall((card["performance"] or "") + (card["limitations"] or ""))) - sourced)
    print("missing from card:", missing or "none")
    print("constants not found in their file:", bad_const or "none")
    print("card numbers without a source row:", unsourced or "none")
    return 1 if missing or bad_const or unsourced else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    acc = task_rows()
    sample = sample_rows()
    pcc, pcc_p150 = pcc_rows("ttsim"), pcc_rows("p150")
    neg = negatives()
    p150_acc = p150_task_rows()
    p150 = p150_numbers()
    cov = coverage_numbers()
    chained_numbers()
    context_numbers()
    speed_numbers()
    breakdown_numbers()
    SOURCES.extend(CONSTANTS)
    tables = "\n".join(["| eval | split | this package, fast (p150) | this package, accurate (p150) | fp32 CPU reference | N |",
                        "| --- | --- | --- | --- | --- | --- |", *p150_acc, "",
                        "| eval | split | this package, fast (ttsim) | this package, accurate (ttsim) | fp32 CPU reference | N |",
                        "| --- | --- | --- | --- | --- | --- |", *sample, *acc, "",
                        "| stage | PCC gate | fast (p150) | accurate (p150) | N |", "| --- | --- | --- | --- | --- |", *pcc_p150, "",
                        "| stage | PCC gate | fast (ttsim) | accurate (ttsim) | N |", "| --- | --- | --- | --- | --- |", *pcc, "",
                        "negatives: " + json.dumps(neg), "p150a: " + json.dumps(p150), "coverage: " + json.dumps(cov)])
    if a.check:
        return check_card()
    (REPO / "packaging" / "card_tables.md").write_text(tables + "\n")
    lines = ["# Card sources", "", "Every number in `card.performance` and `card.limitations` of `tt-model.yaml` (and the device result under the example image in `card.usage`), with the committed file and key "
             "it comes from; for a protocol or structure constant, the key is the literal the file contains. Generated by "
             "`packaging/card_numbers.py`; `--check` fails if a sourced number is missing from the card, a constant's literal "
             "is missing from its file, or a number in `card.performance` or `card.limitations` has no row here.", "",
             "| number | file | key |", "| --- | --- | --- |"]
    seen = set()
    esc = lambda v: v.replace("|", "\\|")  # noqa: E731
    for t, rel, key in SOURCES:
        if (t, rel, key) not in seen:
            seen.add((t, rel, key))
            lines.append(f"| {esc(t)} | `{esc(rel)}` | `{esc(key)}` |")
    (REPO / "packaging" / "CARD_SOURCES.md").write_text("\n".join(lines) + "\n")
    print(tables)
    return 0


if __name__ == "__main__":
    sys.exit(main())
