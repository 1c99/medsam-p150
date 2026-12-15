# SPDX-License-Identifier: Apache-2.0
"""Host tests for the sim job queue (jobs/run_queue.sh, jobs/queue_status.sh) and its harvest and gate scripts."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
JOBS = REPO / "jobs"
GATES = REPO / "code" / "tt_medsam" / "tests" / "test_e2e_device.gates.json"

pytestmark = pytest.mark.skipif(not JOBS.is_dir(), reason="jobs/ (the development job queue) is not in this checkout")


def write_jobs(path: Path, jobs: list[tuple[str, str, str]]) -> Path:
    path.write_text("# name\test_s\toutputs\tcmd\n" + "".join(f"{n}\t10\t{o}\t{c}\n" for n, o, c in jobs))
    return path


def shim_path(tmp: Path) -> dict:
    """macOS has no setsid; the shim drops -w and execs the rest, which is what setsid -w does for exit status."""
    bin_ = tmp / "bin"
    bin_.mkdir(exist_ok=True)
    shim = bin_ / "setsid"
    shim.write_text('#!/usr/bin/env bash\n[ "$1" = -w ] && shift\nexec "$@"\n')
    shim.chmod(0o755)
    return {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}"}


def run_queue(tmp: Path, jobfile: Path, n: int):
    env = shim_path(tmp)
    return subprocess.run(["bash", str(JOBS / "run_queue.sh"), str(jobfile), str(tmp / "logs"), str(n), str(tmp),
                           str(tmp / "state")], env=env, capture_output=True, text=True, timeout=60)


def status(tmp: Path, jobfile: Path) -> str:
    return subprocess.run(["bash", str(JOBS / "queue_status.sh"), str(jobfile), str(tmp / "logs"), str(tmp / "state")],
                          capture_output=True, text=True, timeout=30).stdout


def test_runner_parallel_exit_files_and_resume(tmp_path):
    # a and b meet at a barrier: each waits for the other's file, so they pass only when run at the same time
    barrier = "touch {me}; for i in $(seq 100); do [ -f {other} ] && break; sleep 0.1; done; [ -f {other} ]"
    jobfile = write_jobs(tmp_path / "q.jobs", [
        ("a", "-", "echo run >> count_a; " + barrier.format(me="a.ready", other="b.ready")),
        ("b", "-", barrier.format(me="b.ready", other="a.ready")),
        ("c", "-", "echo run >> count_c; exit 3"),
    ])
    r = run_queue(tmp_path, jobfile, 2)
    assert r.returncode == 0, r.stdout + r.stderr
    logs = tmp_path / "logs"
    assert [(logs / f"{j}.log.exit").read_text().strip() for j in "abc"] == ["0", "0", "3"]
    assert (logs / "a.log").read_text().startswith("# q1103 job a, code at ")
    assert "done=2 running=0 failed=1 pending=0 total=3" in status(tmp_path, jobfile)

    r = run_queue(tmp_path, jobfile, 2)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (tmp_path / "count_a").read_text().count("run") == 1, "an exit-0 job ran again"
    assert (tmp_path / "count_c").read_text().count("run") == 2, "a failed job was not retried"


def test_status_counts_pending_and_running(tmp_path):
    jobfile = write_jobs(tmp_path / "q.jobs", [("a", "-", "true"), ("b", "-", "true")])
    (tmp_path / "state" / "b.claim").mkdir(parents=True)
    assert "done=0 running=1 failed=0 pending=1 total=2" in status(tmp_path, jobfile)


def harvest(tmp: Path, jobfile: Path, sha: str):
    return subprocess.run([sys.executable, str(JOBS / "harvest.py"), str(jobfile), "--logdir", str(tmp / "logs"),
                           "--repo", str(tmp), "--sha", sha], capture_output=True, text=True, timeout=30)


def finished(tmp: Path, name: str, sha: str, rc: int = 0, dirty: int = 0):
    logs = tmp / "logs"
    logs.mkdir(exist_ok=True)
    (logs / f"{name}.log").write_text(f"# q1103 job {name}, code at {sha} ({dirty} dirty files), started x\nok\n")
    (logs / f"{name}.log.exit").write_text(f"{rc}\n")


def test_harvest_accepts_only_pinned_finished_jobs_with_outputs(tmp_path):
    sha = "a" * 40
    jobfile = write_jobs(tmp_path / "q.jobs", [("good", "out/good.json", "true"), ("other_sha", "-", "true"),
                                               ("no_output", "out/missing.json", "true"), ("dirty", "-", "true")])
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "good.json").write_text("{}")
    finished(tmp_path, "good", sha)
    finished(tmp_path, "other_sha", "b" * 40)
    finished(tmp_path, "no_output", sha)
    finished(tmp_path, "dirty", sha, dirty=2)
    r = harvest(tmp_path, jobfile, sha)
    assert r.returncode == 1, r.stdout
    lines = dict(line.split(" ", 1) for line in r.stdout.splitlines() if line.split(" ", 1)[0] in
                 {"good", "other_sha", "no_output", "dirty"})
    assert lines["good"].startswith("ok")
    assert "code at" in lines["other_sha"] and "code at" in lines["dirty"] and "missing" in lines["no_output"]

    only_good = write_jobs(tmp_path / "good.jobs", [("good", "out/good.json", "true")])
    assert harvest(tmp_path, only_good, sha).returncode == 0


def gate_rows(path: Path, overrides: dict | None = None, drop: str | None = None) -> Path:
    gates = json.loads(GATES.read_text())["gates"]
    with path.open("w") as f:
        for key, g in gates.items():
            if key == drop:
                continue
            value = g["value_at_freeze"] if overrides is None or key not in overrides else overrides[key]
            f.write(json.dumps({"profile": "accurate", "kind": "gate", "key": key, "value": value,
                                "threshold": g["threshold"], "direction": g["direction"], "passed": True}) + "\n")
    return path


def heldout_results(path: Path, dice: list[float]) -> Path:
    rows = [{"id": f"spleen_{i}_z001", "dsc": 0.9, "vs_fp32": {"logits_pcc": 0.9997, "mask_dsc": d, "dsc_ref": 0.9,
                                                                  "iou_abs_err": 0.001}} for i, d in enumerate(dice)]
    path.write_text(json.dumps({"splits": {"heldout": {"samples": rows}}}))
    return path


def gate(tmp: Path, e2e: Path, results: Path):
    return subprocess.run([sys.executable, str(JOBS / "gate.py"), "--gates", str(GATES), "--e2e", str(e2e),
                           "--heldout-results", str(results)], capture_output=True, text=True, timeout=30)


def test_gate_passes_frozen_values_and_reports_margin(tmp_path):
    r = gate(tmp_path, gate_rows(tmp_path / "e2e.jsonl"), heldout_results(tmp_path / "r.json", [0.995, 0.993]))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "heldout pooled: N=2 patients=2 min mask Dice 0.99300 (margin +0.00300)" in r.stdout


def test_gate_recomputes_instead_of_trusting_passed(tmp_path):
    # negative control: the row says passed but the value misses the frozen 0.99 threshold
    e2e = gate_rows(tmp_path / "e2e.jsonl", overrides={"heldout.mask_dice_vs_fp32_min": 0.985})
    r = gate(tmp_path, e2e, heldout_results(tmp_path / "r.json", [0.995]))
    assert r.returncode == 1
    assert "FAIL heldout.mask_dice_vs_fp32_min" in r.stdout


def test_gate_fails_missing_key_and_pooled_miss(tmp_path):
    r = gate(tmp_path, gate_rows(tmp_path / "e2e.jsonl", drop="gate.logits_pcc_vs_fp32_min"),
             heldout_results(tmp_path / "r.json", [0.995]))
    assert r.returncode == 1 and "MISSING gate.logits_pcc_vs_fp32_min" in r.stdout
    r = gate(tmp_path, gate_rows(tmp_path / "e2e.jsonl"), heldout_results(tmp_path / "r.json", [0.995, 0.989]))
    assert r.returncode == 1 and "FAIL heldout pooled mask_dice_vs_fp32_min" in r.stdout
