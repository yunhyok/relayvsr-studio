"""QProcess wrapper around the JSON-lines engine worker."""

from __future__ import annotations

import itertools
import json
import logging
import os

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QTimer, Signal

from ..bootstrap.envmgr import EnvironmentManager

log = logging.getLogger(__name__)


class WorkerClient(QObject):
    event = Signal(dict)  # every JSON object from the worker
    log_line = Signal(str)  # raw stderr / unparsable stdout
    started = Signal()
    stopped = Signal(int)  # exit code (or -1 on crash)

    cancel_timeout_ms = 20000  # a cancelled job that has not ended by then takes the engine process with it

    def __init__(self, envmgr: EnvironmentManager, parent: QObject | None = None):
        super().__init__(parent)
        self.envmgr = envmgr
        self.process: QProcess | None = None
        self._buffer = b""
        self._ids = itertools.count(1)
        self._expect_exit = False
        self._job_id: int | None = None  # the upscale command that has not reported "finished" yet

    # ------------------------------------------------------------ lifecycle
    def is_running(self) -> bool:
        return self.process is not None and self.process.state() != QProcess.ProcessState.NotRunning

    def start(self) -> None:
        if self.is_running():
            return
        cmd, env = self.envmgr.worker_command()
        process = QProcess(self)
        qenv = QProcessEnvironment()
        for key, value in env.items():
            qenv.insert(key, value)
        process.setProcessEnvironment(qenv)
        process.setProgram(cmd[0])
        process.setArguments(cmd[1:])
        process.setWorkingDirectory(os.path.expanduser("~"))
        process.readyReadStandardOutput.connect(self._on_stdout)
        process.readyReadStandardError.connect(self._on_stderr)
        process.finished.connect(self._on_finished)
        process.errorOccurred.connect(self._on_error)
        self._buffer = b""
        self._expect_exit = False
        self._job_id = None
        self.process = process
        process.start()
        if process.waitForStarted(15000):
            self.started.emit()
        else:
            self.log_line.emit(f"Failed to start worker: {process.errorString()}")
            self.process = None
            process.deleteLater()

    def stop(self, timeout_ms: int = 5000) -> None:
        if not self.is_running():
            return
        self._expect_exit = True
        self.send({"cmd": "shutdown"})
        assert self.process is not None
        if not self.process.waitForFinished(timeout_ms):
            self.process.kill()
            self.process.waitForFinished(3000)

    def kill(self) -> None:
        if self.is_running():
            self._expect_exit = True
            assert self.process is not None
            self.process.kill()
            self.process.waitForFinished(3000)

    # ------------------------------------------------------------- commands
    def send(self, command: dict) -> int:
        """Send a command and return its id, or 0 when the engine process cannot be started."""
        if not self.is_running():
            self.start()
        if not self.is_running() or self.process is None:
            return 0
        cid = command.get("id") or next(self._ids)
        command["id"] = cid
        data = (json.dumps(command, ensure_ascii=False) + "\n").encode("utf-8")
        self.process.write(data)
        return cid

    def probe(self, models_dir: str | None = None, ffmpeg_path: str | None = None) -> int:
        return self.send({"cmd": "probe", "models_dir": models_dir, "ffmpeg_path": ffmpeg_path})

    def upscale(self, job: dict) -> int:
        cid = self.send({"cmd": "upscale", "job": job})
        self._job_id = cid or None
        return cid

    def plan(self, job: dict) -> int:
        return self.send({"cmd": "plan", "job": job})

    def pause(self, paused: bool) -> None:
        if self.is_running():
            self.send({"cmd": "pause" if paused else "resume"})

    def cancel(self) -> None:
        """Ask the running job to stop. If that very job is still running after the timeout, the engine is killed."""
        job_id = self._job_id
        if job_id is None or not self.is_running():
            return
        self.send({"cmd": "cancel"})
        QTimer.singleShot(self.cancel_timeout_ms, lambda: self._kill_if_still_running(job_id))

    def unload(self) -> int:
        return self.send({"cmd": "unload"})

    def _kill_if_still_running(self, job_id: int) -> None:
        # Compare with the job that was cancelled: by now the queue may be well into the next one.
        if self._job_id == job_id and self.is_running():
            self.log_line.emit("Worker did not stop after cancel; killing it.")
            self.kill()

    # ------------------------------------------------------------------ IO
    def _on_stdout(self) -> None:
        if self.process is None:
            return
        self._buffer += bytes(self.process.readAllStandardOutput())
        while b"\n" in self._buffer:
            line, self._buffer = self._buffer.split(b"\n", 1)
            text = line.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            if text.startswith("{"):
                try:
                    obj = json.loads(text)
                except json.JSONDecodeError:
                    self.log_line.emit(text)
                    continue
                if not isinstance(obj, dict):
                    self.log_line.emit(text)
                    continue
                if obj.get("type") == "finished" and obj.get("id") == self._job_id:
                    self._job_id = None
                self.event.emit(obj)
            else:
                self.log_line.emit(text)

    def _on_stderr(self) -> None:
        if self.process is None:
            return
        text = bytes(self.process.readAllStandardError()).decode("utf-8", errors="replace")
        for line in text.splitlines():
            if line.strip():
                self.log_line.emit(line.rstrip())

    def _on_finished(self, code: int, status) -> None:  # noqa: ANN001
        self._on_stdout()  # whatever the process wrote last (its "finished" event, for example)
        self._on_stderr()
        crashed = status == QProcess.ExitStatus.CrashExit
        if not self._expect_exit:
            self.log_line.emit(f"Worker exited (code={code}, crashed={crashed}).")
        process, self.process = self.process, None
        self._job_id = None
        if process is not None:
            process.deleteLater()
        self.stopped.emit(-1 if crashed else code)

    def _on_error(self, error) -> None:  # noqa: ANN001
        if self.process is not None:
            self.log_line.emit(f"Worker process error: {self.process.errorString()}")


__all__ = ["WorkerClient"]
