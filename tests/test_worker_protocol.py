"""The JSON-lines worker: commands take effect in the order they were sent."""

import json
import threading
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("av")
pytest.importorskip("diffusers")

from relayvsr_studio.engine import worker as worker_module  # noqa: E402
from relayvsr_studio.engine.pipeline import JobCancelled  # noqa: E402
from relayvsr_studio.engine.worker import Worker, serve  # noqa: E402


class FakeEngine:
    """Runs until cancelled (or for ``duration`` seconds), honouring pause like the real one."""

    def __init__(self, duration=1.0, fail=None, ignore_cancel=False):
        self.duration, self.fail, self.ignore_cancel = duration, fail, ignore_cancel
        self.started = threading.Event()
        self.unloaded = 0
        self.paused_seen = False

    def run(self, cfg, emit, cancelled, paused):
        self.started.set()
        if self.fail:
            raise self.fail
        emit({"type": "stage", "stage": "run"})
        end = time.time() + self.duration
        while time.time() < end:
            if cancelled() and not self.ignore_cancel:
                raise JobCancelled("cancelled")
            if paused():
                self.paused_seen = True
                end += 0.01
            time.sleep(0.01)
        return SimpleNamespace(to_dict=lambda: {"output": cfg.output})

    def ensure_gpu(self):
        raise RuntimeError("No CUDA GPU detected. RelayVSR Studio requires an NVIDIA GPU with CUDA.")

    def unload(self):
        self.unloaded += 1


class Recorder:
    def __init__(self):
        self.events, self._condition = [], threading.Condition()

    def __call__(self, event):
        with self._condition:
            self.events.append(event)
            self._condition.notify_all()

    def wait_for(self, kind, timeout=10):
        deadline = time.time() + timeout
        with self._condition:
            while True:
                found = [event for event in self.events if event["type"] == kind]
                if found:
                    return found[-1]
                remaining = deadline - time.time()
                assert remaining > 0, f"no {kind!r} event; got {[event['type'] for event in self.events]}"
                self._condition.wait(remaining)


JOB = {"input": "in.mp4", "output": "out.mp4"}


def test_cancel_right_after_upscale_is_never_lost():
    """Both commands may already be waiting in the pipe when the worker starts reading."""
    for _ in range(50):
        engine, recorder = FakeEngine(duration=5), Recorder()
        worker = Worker(engine, recorder)
        assert worker.dispatch({"cmd": "upscale", "id": 1, "job": JOB})
        assert worker.dispatch({"cmd": "cancel", "id": 2})
        finished = recorder.wait_for("finished")
        assert finished == {"type": "finished", "id": 1, "ok": False, "cancelled": True}


def test_cancel_of_one_job_does_not_leak_into_the_next():
    engine, recorder = FakeEngine(duration=0.2), Recorder()
    worker = Worker(engine, recorder)
    worker.dispatch({"cmd": "upscale", "id": 1, "job": JOB})
    worker.dispatch({"cmd": "cancel"})
    assert recorder.wait_for("finished")["cancelled"] is True
    recorder.events.clear()
    worker.dispatch({"cmd": "upscale", "id": 2, "job": JOB})
    finished = recorder.wait_for("finished")
    assert finished["id"] == 2 and finished["ok"] is True  # the old cancel is gone, the old pause too
    worker.dispatch({"cmd": "cancel"})  # nothing is running: must not affect a later job
    recorder.events.clear()
    worker.dispatch({"cmd": "upscale", "id": 3, "job": JOB})
    assert recorder.wait_for("finished")["ok"] is True


def test_pause_and_resume_reach_the_running_job():
    engine, recorder = FakeEngine(duration=0.3), Recorder()
    worker = Worker(engine, recorder)
    worker.dispatch({"cmd": "upscale", "id": 1, "job": JOB})
    assert engine.started.wait(5)
    worker.dispatch({"cmd": "pause", "id": 2})
    assert recorder.wait_for("paused")["id"] == 2
    time.sleep(0.2)
    worker.dispatch({"cmd": "resume", "id": 3})
    assert recorder.wait_for("finished")["ok"] is True and engine.paused_seen


def test_errors_end_the_job_with_a_finished_event():
    recorder = Recorder()
    worker = Worker(FakeEngine(fail=ValueError("Input has no video stream.")), recorder)
    worker.dispatch({"cmd": "upscale", "id": 7, "job": JOB})
    finished = recorder.wait_for("finished")
    assert finished["ok"] is False and "Input has no video stream" in finished["error"] and "traceback" in finished

    engine, recorder = FakeEngine(fail=RuntimeError("CUDA out of memory")), Recorder()
    Worker(engine, recorder).dispatch({"cmd": "upscale", "id": 8, "job": JOB})
    recorder.wait_for("finished")
    assert engine.unloaded == 1  # models are dropped so the next job starts from a clean GPU

    recorder = Recorder()
    Worker(FakeEngine(), recorder).dispatch({"cmd": "upscale", "id": 9, "job": {"output": "x"}})  # no input
    assert recorder.wait_for("finished")["ok"] is False


def test_shutdown_stops_the_running_job_first(monkeypatch):
    """Closing the application must let the job remove its temporary files."""
    engine, recorder = FakeEngine(duration=30), Recorder()
    worker = Worker(engine, recorder)
    worker.dispatch({"cmd": "upscale", "id": 1, "job": JOB})
    assert engine.started.wait(5)
    started = time.time()
    assert worker.dispatch({"cmd": "shutdown"}) is False
    kinds = [event["type"] for event in recorder.events]
    assert kinds.index("finished") < kinds.index("bye") and time.time() - started < 2

    monkeypatch.setattr(worker_module, "SHUTDOWN_GRACE_SECONDS", 0.3)
    engine, recorder = FakeEngine(duration=30, ignore_cancel=True), Recorder()
    worker = Worker(engine, recorder)
    worker.dispatch({"cmd": "upscale", "id": 1, "job": JOB})
    assert engine.started.wait(5)
    started = time.time()
    worker.dispatch({"cmd": "shutdown"})
    assert time.time() - started < 2 and recorder.events[-1] == {"type": "bye"}  # a stuck job cannot block the exit


def test_probe_lists_gpus_even_without_cuda(monkeypatch):
    from relayvsr_studio.engine import devices

    cards = [devices.PhysicalGpu(0, "NVIDIA GeForce RTX 5070 Ti", "GPU-aaaa", 16 << 30, 15 << 30), devices.PhysicalGpu(1, "NVIDIA GeForce RTX 5080", "GPU-bbbb", 16 << 30, 16 << 30)]
    monkeypatch.setattr(devices, "list_gpus", lambda: cards)
    monkeypatch.setenv(devices.SELECTION_ENV, "GPU-bbbb")
    recorder = Recorder()
    Worker(FakeEngine(), recorder).dispatch({"cmd": "probe", "id": 4})
    probe = recorder.wait_for("probe")
    assert probe["id"] == 4 and probe["gpu"] == {"available": False} and "No CUDA GPU" in probe["error"]
    assert [gpu["index"] for gpu in probe["gpus"]] == [0, 1] and probe["gpus"][1]["name"].endswith("5080")
    assert probe["selected"] == "GPU-bbbb" and "pyav" in probe["encoders"]


def test_serve_reads_lines_and_survives_garbage():
    engine, recorder = FakeEngine(duration=0.1), Recorder()
    lines = [
        "\n",
        "not json\n",
        "[1, 2]\n",
        json.dumps({"cmd": "nonsense", "id": 5}) + "\n",
        json.dumps({"cmd": "unload", "id": 6}) + "\n",
        json.dumps({"cmd": "upscale", "id": 7, "job": JOB}) + "\n",
    ]
    serve(Worker(engine, recorder), lines)  # the input ends without a shutdown command
    recorder.wait_for("bye")
    recorder.wait_for("unloaded")
    deadline = time.time() + 5
    while time.time() < deadline and not any(event.get("id") == 5 for event in recorder.events):
        time.sleep(0.01)
    messages = [event.get("message", "") for event in recorder.events if event["type"] == "error"]
    assert any("Bad JSON" in m for m in messages) and any("JSON objects" in m for m in messages) and any("Unknown command" in m for m in messages)
    assert recorder.wait_for("finished")["id"] == 7  # the job that was running when the input ended was stopped, not abandoned
