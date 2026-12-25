"""speed_table.py without a device: row labels, the render, the bitwise check, the served part against a local server,
and the p150 first-hour script."""

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[3]


def load():
    spec = importlib.util.spec_from_file_location("medsam_speed_table", REPO / "code" / "scripts" / "speed_table.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def st():
    return load()


def record(st, row, where, values, **kw):
    return st.make_record(row, where=where, profile="fast", values_ms=values, traced=kw.pop("traced", where == "p150"), **kw)


def test_every_row_without_a_record_renders_as_not_yet_run(st):
    table = st.render([], "fast")
    for row in st.ROWS.values():
        assert row.label in table
    assert table.count("runs on p150; not yet run") == len(st.ROWS)


def test_a_ttsim_row_renders_as_sim_seconds_and_never_as_milliseconds(st):
    table = st.render([record(st, "decoder_device_per_box", "ttsim", [61234.5, 59000.0], traced=False,
                              trace_error="Not supported for slow dispatch")], "fast")
    line = next(ln for ln in table.splitlines() if st.ROWS["decoder_device_per_box"].label in ln)
    assert "not a speed" in line and "s ttsim wall" in line and " ms" not in line
    assert "untraced" in line
    assert "runs on p150; not yet run" in line


def test_a_p150_row_renders_milliseconds_with_spread_and_trace(st):
    table = st.render([record(st, "encoder_device", "p150", [10.0, 12.0, 11.0])], "fast")
    line = next(ln for ln in table.splitlines() if st.ROWS["encoder_device"].label in ln)
    assert "11.0 ms" in line and "min 10.0" in line and "max 12.0" in line and "n=3" in line and "trace replay" in line


@pytest.mark.parametrize("check", [{"equal": False, "n_diff": 3, "n": 9, "max_abs": 0.5},
                                   {"logits": {"equal": True}, "iou": {"equal": False, "n_diff": 1}}])
def test_a_record_whose_trace_replay_differs_from_untraced_renders_no_number(st, check):
    rec = record(st, "decoder_device_per_box", "p150", [4.25, 4.5], bitwise_vs_untraced=check)
    row = [ln for ln in st.render([rec], "fast").splitlines() if "Mask decoder" in ln][0]
    assert "4.2" not in row and "4.5" not in row
    assert "trace replay differs from the untraced run" in row
    ok = record(st, "decoder_device_per_box", "p150", [4.25], bitwise_vs_untraced={"equal": True})
    assert "4.2 ms" in st.render([ok], "fast")


def test_the_newest_record_per_row_wins_and_other_profiles_are_ignored(st):
    old = record(st, "python_call", "p150", [50.0], traced=False)
    new = record(st, "python_call", "p150", [40.0], traced=False)
    other = st.make_record("python_call", where="p150", profile="accurate", values_ms=[99.0], traced=False)
    assert "40.0 ms" in st.render([old, new, other], "fast") and "99.0" not in st.render([old, new, other], "fast")


def test_records_only_come_from_p150_or_ttsim(st):
    with pytest.raises(ValueError, match="where"):
        record(st, "python_call", "rtx5090", [1.0], traced=False)
    with pytest.raises(ValueError, match="row"):
        record(st, "gpu_reference", "p150", [1.0], traced=False)
    assert "GPU" not in st.render([], "fast") and "gpu" not in st.render([], "fast").lower()


def test_bitwise_check_passes_on_equal_tensors_and_fails_on_one_bf16_ulp(st):
    a = torch.randn(1, 1, 64, 64).to(torch.bfloat16)
    assert st.bitwise(a, a.clone()) == {"equal": True, "n_diff": 0, "n": a.numel(), "max_abs": 0.0}
    b = a.clone()
    b.view(torch.int16).view(-1)[7] += 1
    got = st.bitwise(a, b)
    assert got["equal"] is False and got["n_diff"] == 1 and got["max_abs"] > 0
    assert st.bitwise(a, a.float())["equal"] is False


class _Fixed(BaseHTTPRequestHandler):
    seen = []
    info = {"backend": "tt", "profile": "fast", "simulator": False, "hardware": "p150", "device": {"arch": "blackhole"}}

    def do_GET(self):
        out = json.dumps(self.info).encode()
        self.send_response(200 if self.path == "/info" else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Fixed.seen.append(body)
        out = json.dumps({"masks": [{"area_px": 1}], "timing_ms": {"e2e": 3.5, "encoder": 2.0}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


def test_served_part_posts_the_sample_and_times_each_request(st):
    srv = HTTPServer(("127.0.0.1", 0), _Fixed)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        rec = st.served_part(f"http://127.0.0.1:{srv.server_port}", profile="fast", iters=3)
    finally:
        srv.shutdown()
    assert rec["row"] == "served_predict" and rec["ms"]["n"] == 3 and rec["ms"]["min"] > 0
    assert rec["server_timing_ms"]["e2e"]["p50"] == 3.5
    assert len(_Fixed.seen) == 4, "one warm-up request, then the timed ones"
    assert len(_Fixed.seen[0]["boxes"]) == 1
    assert rec["where"] == "p150" and rec["server_info"]["device"] == {"arch": "blackhole"}


def serve(handler):
    srv = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@pytest.mark.parametrize("info, where", [({"simulator": True}, "ttsim"), ({"simulator": False}, "p150")])
def test_served_part_takes_where_from_the_server_not_the_client(st, monkeypatch, info, where):
    if where == "p150":
        monkeypatch.setenv("TT_METAL_SIMULATOR", "/client/side/libttsim.so")
    else:
        monkeypatch.delenv("TT_METAL_SIMULATOR", raising=False)
    srv = serve(type("H", (_Fixed,), {"info": {**_Fixed.info, **info}}))
    try:
        rec = st.served_part(f"http://127.0.0.1:{srv.server_port}", profile="fast", iters=1)
    finally:
        srv.shutdown()
    assert rec["where"] == where


@pytest.mark.parametrize("info, why", [({"backend": "cpu_fp32"}, "backend"), ({"profile": "accurate"}, "profile")])
def test_served_part_refuses_a_server_that_is_not_the_tt_backend_and_profile_asked_for(st, info, why):
    srv = serve(type("H", (_Fixed,), {"info": {**_Fixed.info, **info}}))
    n = len(_Fixed.seen)
    try:
        with pytest.raises(RuntimeError, match=why):
            st.served_part(f"http://127.0.0.1:{srv.server_port}", profile="fast", iters=1)
    finally:
        srv.shutdown()
    assert len(_Fixed.seen) == n, "no /predict was sent"


def test_served_part_fails_on_a_non_200(st):
    class Bad(_Fixed):
        def do_POST(self):
            self.send_response(503)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

    srv = HTTPServer(("127.0.0.1", 0), Bad)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with pytest.raises(RuntimeError, match="HTTP 503"):
            st.served_part(f"http://127.0.0.1:{srv.server_port}", profile="fast", iters=1)
    finally:
        srv.shutdown()


FAKE_PYTHON = """#!/usr/bin/env bash
echo "$*" >> "$CALLS"
case "$*" in *"-m uvicorn"*) exec sleep 30 ;; esac
"""


def first_hour(tmp_path, *, healthy=True, **env):
    import os
    import subprocess

    bin_ = tmp_path / "bin"
    bin_.mkdir()
    for name, body in (("python", FAKE_PYTHON), ("curl", f"#!/usr/bin/env bash\nexit {0 if healthy else 7}\n")):
        (bin_ / name).write_text(body)
        (bin_ / name).chmod(0o755)
    calls = tmp_path / "calls"
    run_env = {k: v for k, v in os.environ.items() if k != "TT_METAL_SIMULATOR"}
    run_env.update(PATH=f"{bin_}:{run_env['PATH']}", CALLS=str(calls), OUT=str(tmp_path / "out"), PORT="20999",
                   HEALTH_TRIES="2", **env)
    p = subprocess.run(["bash", str(REPO / "packaging" / "p150_first_hour.sh"), "fast"], env=run_env,
                       capture_output=True, text=True, timeout=60)
    lines = calls.read_text().splitlines() if calls.exists() else []
    return p, lines


def test_p150_first_hour_runs_device_python_server_served_then_render(tmp_path):
    p, calls = first_hour(tmp_path)
    assert p.returncode == 0, p.stderr
    steps = [next(w for w in ("--part device", "--part python", "-m uvicorn", "--part served", "--render") if w in c)
             for c in calls]
    assert steps == ["--part device", "--part python", "-m uvicorn", "--part served", "--render"]
    jsonl = str(tmp_path / "out" / "p150_fast.jsonl")
    assert all(f"--out {jsonl}" in c for c in calls if "--part" in c)
    assert "--url http://127.0.0.1:20999" in calls[3] and f"--render {jsonl}" in calls[4]


def test_p150_first_hour_refuses_to_run_under_the_simulator(tmp_path):
    p, calls = first_hour(tmp_path, TT_METAL_SIMULATOR="/x/libttsim.so")
    assert p.returncode == 2 and "TT_METAL_SIMULATOR" in p.stderr and calls == []


def test_p150_first_hour_stops_when_the_server_never_gets_healthy(tmp_path):
    p, calls = first_hour(tmp_path, healthy=False)
    assert p.returncode == 1 and "not healthy after 2 s" in p.stderr
    assert not any("--part served" in c or "--render" in c for c in calls)


def test_device_time_excludes_the_upload_and_times_replay_up_to_sync(st, monkeypatch):
    import sys
    from types import SimpleNamespace

    from tt_medsam.tests.test_trace_host import FakeTensor, FakeTtnn, doubler
    from tt_medsam.tt.trace import Traced

    now = [0.0]
    cost = {"copy": 100.0, "execute": 1.0, "sync": 0.5}

    class Clocked(FakeTtnn):
        def copy_host_to_device_tensor(self, host, device_tensor, cq_id=None):
            super().copy_host_to_device_tensor(host, device_tensor, cq_id)
            now[0] += cost["copy"]

        def execute_trace(self, device, trace_id, *, cq_id=None, blocking=True):
            super().execute_trace(device, trace_id, cq_id=cq_id, blocking=blocking)
            now[0] += cost["execute"]

    def sync():
        fake.calls.append("sync")
        now[0] += cost["sync"]

    fake = Clocked()
    monkeypatch.setitem(sys.modules, "ttnn", fake)
    t = Traced.capture(SimpleNamespace(), doubler(fake), (FakeTensor((1, 4)),))
    fake.calls.clear()
    ms = st.time_replay(t, (FakeTensor((1, 4), value=2.0),), sync, iters=3, clock=lambda: now[0] / 1e3)
    assert ms == pytest.approx([1.5, 1.5, 1.5])
    assert fake.calls == ["copy", "sync"] + [("execute", "tid-1", False), "sync"] * 3


@pytest.mark.parametrize("row", ["encoder_device", "decoder_device_per_box"])
def test_an_untraced_device_record_from_p150_is_not_shown_as_device_time(st, row):
    rec = record(st, row, "p150", [812.0], traced=False, trace_error="capture failed: out of trace region")
    line = next(ln for ln in st.render([rec], "fast").splitlines() if st.ROWS[row].label in ln)
    assert "812" not in line and "capture failed: out of trace region" in line
    assert "812.0 ms" in st.render([record(st, "python_call", "p150", [812.0], traced=False)], "fast")


def test_trace_error_keeps_the_reason_line_not_the_backtrace(st):
    msg = "TT_THROW @ sd_mesh_command_queue.cpp:488: tt::exception\ninfo:\nNot supported for slow dispatch\nbacktrace:\n --- frame"
    assert st.trace_error(msg) == "Not supported for slow dispatch"
    assert st.trace_error("") == "unknown error"


@pytest.mark.skipif(not (REPO / "packaging" / "CARD_SOURCES.md").is_file(),
                    reason="packaging/CARD_SOURCES.md (development notes) is not in this checkout")
def test_card_sources_table_has_three_cells_on_every_row():
    import re

    lines = (REPO / "packaging" / "CARD_SOURCES.md").read_text().splitlines()
    rows = [ln for ln in lines if ln.startswith("|")]
    assert any("Mask decoder" in ln for ln in rows), "the speed table lines are listed"
    bad = [ln for ln in rows if len(re.split(r"(?<!\\)\|", ln)) != 5]
    assert bad == []


@pytest.mark.parametrize("traced", [True, False])
def test_served_part_records_whether_the_server_replays_traces(st, traced):
    srv = serve(type("H", (_Fixed,), {"info": {**_Fixed.info, "device": {"arch": "blackhole", "traced": traced}}}))
    try:
        rec = st.served_part(f"http://127.0.0.1:{srv.server_port}", profile="fast", iters=1)
    finally:
        srv.shutdown()
    assert rec["traced"] is traced


@pytest.mark.parametrize("row", ["python_call", "served_predict"])
def test_a_traced_end_to_end_row_renders_as_traced(st, row):
    line = [ln for ln in st.render([record(st, row, "p150", [190.0], traced=True)], "fast").splitlines()
            if st.ROWS[row].label in ln][0]
    assert "190.0 ms" in line and ", traced, p150" in line


@pytest.mark.parametrize("script", ["speed_table", "bench"])
def test_the_scripts_need_no_reference_json(script, monkeypatch):
    """Their sample box comes from the shipped mask, and is the one the recorded accuracy check used."""
    path = REPO / "code" / "scripts" / f"{script}.py"
    spec = importlib.util.spec_from_file_location(f"medsam_{script}_box", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    recorded = json.loads((REPO / "eval" / "v2" / "reference_manifest.v2.json").read_text())["inputs"]["sample"]
    missing = None
    try:
        if script == "bench":   # main() up to the end of the host stages: no model, no device
            monkeypatch.setattr("sys.argv", ["bench.py", "--host-only", "--iters", "1"])
            assert mod.main() == 0
        ref, image_path = mod.sample()
    except FileNotFoundError as e:   # asserted outside: conftest.py skips on a missing reference.json
        missing = Path(e.filename).name
    assert missing is None, f"{script}.py reads {missing}, which is not in the release"
    assert ref["box_xyxy"] == recorded["items"][0]["boxes_xyxy"][0]
    assert (ref["height"], ref["width"], image_path.name) == (512, 512, "spleen_10_z026.png")
