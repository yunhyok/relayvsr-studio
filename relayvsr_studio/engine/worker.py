"""JSON-lines worker process used by the GUI.

stdin  <- one JSON object per line: {"cmd": "probe" | "media" | "plan" | "upscale" | "pause" | "resume" | "cancel" | "unload" | "shutdown", ...}
stdout -> one JSON object per line: {"type": ..., ...}; every reply to a command carries its "id".

The GPU is chosen before CUDA starts: the ``RELAYVSR_GPU`` environment variable (NVML index
or UUID) restricts the process to one card, see ``devices.py``.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import traceback

from . import devices

_write_lock = threading.Lock()

SHUTDOWN_GRACE_SECONDS = 3.0  # a running job gets this long to stop and remove its temporary files


def emit(obj: dict) -> None:
    line = json.dumps(obj, ensure_ascii=False, default=str)
    with _write_lock:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


class _EventLogHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:  # noqa: D401
        try:
            emit({"type": "log", "level": record.levelname.lower(), "logger": record.name, "message": self.format(record)})
        except Exception:  # noqa: BLE001
            pass


class _Job:
    def __init__(self, command: dict):
        self.command = command
        self.cancel = threading.Event()
        self.pause = threading.Event()
        self.thread: threading.Thread | None = None


class Worker:
    """Command dispatcher. ``engine`` needs ``run``, ``plan``, ``ensure_gpu`` and ``unload``."""

    def __init__(self, engine, emit=emit):
        self.engine = engine
        self.emit = emit
        self.busy = threading.Lock()  # one upscale at a time
        self.jobs: list[_Job] = []  # received and not finished; guarded by ``_jobs_lock``
        self._jobs_lock = threading.Lock()

    # ------------------------------------------------------------- commands
    def dispatch(self, command: dict) -> bool:
        """Handle one command; False means the process should exit.

        Runs on the reader thread, so commands take effect in the order they were sent: a
        ``cancel`` that follows an ``upscale`` always reaches that job, even before its thread runs.
        """
        cmd = command.get("cmd")
        cid = command.get("id")
        if cmd in ("pause", "resume"):
            for job in self._active():
                job.pause.set() if cmd == "pause" else job.pause.clear()
            self.emit({"type": "paused" if cmd == "pause" else "resumed", "id": cid})
        elif cmd == "cancel":
            for job in self._active():
                job.cancel.set()
            self.emit({"type": "cancelling", "id": cid})
        elif cmd == "shutdown":
            self.shutdown()
            return False
        elif cmd == "upscale":
            job = _Job(command)
            with self._jobs_lock:
                self.jobs.append(job)
            job.thread = threading.Thread(target=self._safe, args=(self._upscale, job), daemon=True)
            job.thread.start()
        else:
            threading.Thread(target=self._safe, args=(self._handle, command), daemon=True).start()
        return True

    def shutdown(self) -> None:
        """Stop running jobs and give them a moment to remove their temporary files."""
        jobs = self._active()
        for job in jobs:
            job.cancel.set()
        for job in jobs:
            if job.thread is not None:
                job.thread.join(timeout=SHUTDOWN_GRACE_SECONDS)
        self.emit({"type": "bye"})

    def _active(self) -> list[_Job]:
        with self._jobs_lock:
            return list(self.jobs)

    def _safe(self, function, argument) -> None:
        command = argument.command if isinstance(argument, _Job) else argument
        try:
            function(argument)
        except Exception as error:  # noqa: BLE001
            self.emit({"type": "error", "id": command.get("id"), "message": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()})

    def _upscale(self, job: _Job) -> None:
        from .pipeline import JobCancelled, JobConfig

        cid = job.command.get("id")
        try:
            with self.busy:
                try:
                    cfg = JobConfig.from_dict(job.command["job"])
                    result = self.engine.run(cfg, lambda event: self.emit({**event, "id": cid}), job.cancel.is_set, job.pause.is_set)
                    reply = {"type": "finished", "id": cid, "ok": True, "result": result.to_dict()}
                except JobCancelled:
                    reply = {"type": "finished", "id": cid, "ok": False, "cancelled": True}
                except Exception as error:  # noqa: BLE001
                    reply = {"type": "finished", "id": cid, "ok": False, "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()}
                    if "out of memory" in str(error).lower():
                        self.engine.unload()
        finally:
            with self._jobs_lock:
                self.jobs.remove(job)
        self.emit(reply)

    def _handle(self, command: dict) -> None:
        cmd = command.get("cmd")
        cid = command.get("id")
        if cmd == "probe":
            from . import media

            payload = {
                "type": "probe",
                "id": cid,
                "encoders": media.available_encoders(command.get("ffmpeg_path")),
                "gpus": [gpu.to_dict() for gpu in devices.list_gpus()],
                "selected": os.environ.get(devices.SELECTION_ENV) or "",
            }
            try:
                payload["gpu"] = self.engine.ensure_gpu().to_dict()
            except RuntimeError as error:  # no usable CUDA device: say so, but still list the cards
                payload["gpu"] = {"available": False}
                payload["error"] = str(error)
            if command.get("models_dir"):
                from pathlib import Path

                from .checkpoints import inspect_checkpoint

                models = {}
                for file in Path(command["models_dir"]).rglob("*.safetensors"):
                    try:
                        ck = inspect_checkpoint(file)
                        models[str(file)] = {"component": ck.component, "scale": ck.scale, "size": ck.size_bytes}
                    except (ValueError, OSError):
                        continue
                payload["models"] = models
            self.emit(payload)
        elif cmd == "media":
            from . import media

            info = media.probe(command["path"], command.get("fps"))
            self.emit({"type": "media", "id": cid, "media": info.to_dict()})
        elif cmd == "plan":
            from . import media
            from .pipeline import JobConfig

            cfg = JobConfig.from_dict(command["job"])
            info = media.probe(cfg.input, cfg.fps)
            plan, _, _ = self.engine.plan(cfg, info)
            self.emit({"type": "plan", "id": cid, "plan": plan.to_dict(), "media": info.to_dict()})
        elif cmd == "unload":
            self.engine.unload()
            self.emit({"type": "unloaded", "id": cid})
        else:
            self.emit({"type": "error", "id": cid, "message": f"Unknown command {cmd!r}"})


def serve(worker: Worker, lines) -> None:
    """Feed JSON lines to ``worker`` until the input ends or a shutdown command arrives."""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            command = json.loads(line)
        except json.JSONDecodeError as error:
            worker.emit({"type": "error", "message": f"Bad JSON: {error}"})
            continue
        if not isinstance(command, dict):
            worker.emit({"type": "error", "message": "Commands must be JSON objects."})
            continue
        if not worker.dispatch(command):
            return
    worker.shutdown()  # the host went away without saying goodbye: stop cleanly all the same


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, handlers=[_EventLogHandler()], format="%(message)s")
    for noisy in ("av", "PIL", "huggingface_hub", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    emit({"type": "hello", "pid": os.getpid(), "python": sys.version.split()[0]})

    # Before torch: CUDA reads CUDA_VISIBLE_DEVICES once, when it starts.
    chosen, warning = devices.apply_selection(os.environ.get(devices.SELECTION_ENV))
    if warning:
        emit({"type": "log", "level": "warning", "logger": __name__, "message": warning})
    elif chosen is not None:
        emit({"type": "log", "level": "info", "logger": __name__, "message": f"Using GPU {chosen.index}: {chosen.name}"})

    import torch  # noqa: F401 - import early so failures surface immediately

    from .pipeline import Engine

    serve(Worker(Engine()), sys.stdin)
    sys.stdout.flush()
    os._exit(0)  # daemon threads may still hold CUDA resources; do not wait for interpreter teardown


if __name__ == "__main__":
    sys.exit(main())
