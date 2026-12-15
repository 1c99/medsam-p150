"""Traced (tt/trace.py) against a fake ttnn that records every call: capture order, replay, input checks, release."""

import sys
from types import SimpleNamespace

import pytest


class FakeTensor:
    def __init__(self, shape, value=0.0):
        self.shape = tuple(shape)
        self.value = value


class FakeTtnn:
    def __init__(self, fail_begin: str | None = None, fail_end: str | None = None):
        self.calls = []
        self.fail_begin = fail_begin
        self.fail_end = fail_end
        self.capturing = False
        self.recorded = []

    def synchronize_device(self, device):
        self.calls.append("sync")

    def begin_trace_capture(self, device, *, cq_id=None):
        self.calls.append("begin")
        if self.fail_begin:
            raise RuntimeError(self.fail_begin)
        self.capturing = True
        return "tid-1"

    def end_trace_capture(self, device, trace_id, *, cq_id=None):
        self.calls.append(("end", trace_id))
        self.capturing = False
        if self.fail_end:
            raise RuntimeError(self.fail_end)

    def execute_trace(self, device, trace_id, *, cq_id=None, blocking=True):
        self.calls.append(("execute", trace_id, blocking))
        for op in self.recorded:
            op()

    def release_trace(self, device, trace_id):
        self.calls.append(("release", trace_id))

    def copy_host_to_device_tensor(self, host, device_tensor, cq_id=None):
        self.calls.append("copy")
        device_tensor.value = host.value


@pytest.fixture
def fake(monkeypatch):
    f = FakeTtnn()
    monkeypatch.setitem(sys.modules, "ttnn", f)
    return f


def doubler(ttnn):
    out = FakeTensor((1, 4))

    def fn(x):
        ttnn.calls.append(("fn", ttnn.capturing))

        def op():
            out.value = 2 * x.value

        op()
        if ttnn.capturing:
            ttnn.recorded.append(op)
        return out

    return fn


def test_capture_compiles_untraced_then_records_once(fake):
    from tt_medsam.tt.trace import Traced

    t = Traced.capture(SimpleNamespace(), doubler(fake), (FakeTensor((1, 4)),))
    assert fake.calls == [("fn", False), "sync", "begin", ("fn", True), ("end", "tid-1"), "sync"]
    assert t.trace_id == "tid-1"


def test_call_copies_inputs_then_replays_and_returns_the_captured_outputs(fake):
    from tt_medsam.tt.trace import Traced

    t = Traced.capture(SimpleNamespace(), doubler(fake), (FakeTensor((1, 4)),))
    fake.calls.clear()
    out = t(FakeTensor((1, 4), value=3.0))
    assert fake.calls == ["copy", ("execute", "tid-1", False)]
    assert out is t.outputs and out[0].value == 6.0
    assert t(FakeTensor((1, 4), value=5.0))[0].value == 10.0


def test_wrong_input_shape_or_count_fails_before_any_device_call(fake):
    from tt_medsam.tt.trace import Traced

    t = Traced.capture(SimpleNamespace(), doubler(fake), (FakeTensor((1, 4)),))
    fake.calls.clear()
    with pytest.raises(ValueError, match=r"input 0 has shape \(1, 5\), the trace was captured with \(1, 4\)"):
        t(FakeTensor((1, 5)))
    with pytest.raises(ValueError, match="1 inputs"):
        t(FakeTensor((1, 4)), FakeTensor((1, 4)))
    assert fake.calls == []


def test_release_is_idempotent_and_a_released_trace_refuses_to_run(fake):
    from tt_medsam.tt.trace import Traced

    t = Traced.capture(SimpleNamespace(), doubler(fake), (FakeTensor((1, 4)),))
    t.release()
    t.release()
    assert fake.calls.count(("release", "tid-1")) == 1
    with pytest.raises(RuntimeError, match="released"):
        t(FakeTensor((1, 4)))


def test_slow_dispatch_refusal_surfaces_as_trace_unavailable(monkeypatch):
    from tt_medsam.tt.trace import TraceUnavailable, Traced

    f = FakeTtnn(fail_begin="TT_THROW: Not supported for slow dispatch")
    monkeypatch.setitem(sys.modules, "ttnn", f)
    with pytest.raises(TraceUnavailable, match="Not supported for slow dispatch"):
        Traced.capture(SimpleNamespace(), doubler(f), (FakeTensor((1, 4)),))


def test_an_error_inside_capture_ends_and_releases_the_trace(fake):
    from tt_medsam.tt.trace import Traced

    def boom(x):
        raise KeyError("op")

    with pytest.raises(KeyError):
        Traced.capture(SimpleNamespace(), boom, (FakeTensor((1, 4)),))
    fake.calls.clear()
    fake.capturing = False

    calls = iter([None, KeyError("op")])

    def fails_in_capture(x):
        e = next(calls)
        if e:
            raise e
        return FakeTensor((1, 4))

    with pytest.raises(KeyError):
        Traced.capture(SimpleNamespace(), fails_in_capture, (FakeTensor((1, 4)),))
    assert ("end", "tid-1") in fake.calls and ("release", "tid-1") in fake.calls


def test_a_failed_end_of_capture_releases_the_trace_and_surfaces_as_trace_unavailable(monkeypatch):
    from tt_medsam.tt.trace import TraceUnavailable, Traced

    f = FakeTtnn(fail_end="TT_THROW: trace region too small")
    monkeypatch.setitem(sys.modules, "ttnn", f)
    with pytest.raises(TraceUnavailable, match="end_trace_capture failed: TT_THROW: trace region too small"):
        Traced.capture(SimpleNamespace(), doubler(f), (FakeTensor((1, 4)),))
    assert f.calls[-2:] == [("end", "tid-1"), ("release", "tid-1")]


def test_a_failed_end_of_capture_after_an_error_inside_capture_keeps_the_original_error(monkeypatch):
    from tt_medsam.tt.trace import Traced

    f = FakeTtnn(fail_end="TT_THROW: end failed")
    monkeypatch.setitem(sys.modules, "ttnn", f)
    calls = iter([None, KeyError("op")])

    def fails_in_capture(x):
        e = next(calls)
        if e:
            raise e
        return FakeTensor((1, 4))

    with pytest.raises(KeyError, match="op"):
        Traced.capture(SimpleNamespace(), fails_in_capture, (FakeTensor((1, 4)),))
    assert f.calls[-2:] == [("end", "tid-1"), ("release", "tid-1")]


def test_load_copies_host_inputs_and_replay_only_executes(fake):
    from tt_medsam.tt.trace import Traced

    t = Traced.capture(SimpleNamespace(), doubler(fake), (FakeTensor((1, 4)),))
    fake.calls.clear()
    t.load(FakeTensor((1, 4), value=5.0))
    assert fake.calls == ["copy"] and t.inputs[0].value == 5.0
    fake.calls.clear()
    assert t.replay() is t.outputs
    assert fake.calls == [("execute", "tid-1", False)]
    with pytest.raises(ValueError, match="input 0 has shape"):
        t.load(FakeTensor((2, 4)))
    t.release()
    with pytest.raises(RuntimeError, match="released"):
        t.replay()
