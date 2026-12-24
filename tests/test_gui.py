"""The window driven without a display, talking to a stand-in engine process."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from relayvsr_studio import __version__  # noqa: E402
from relayvsr_studio.app import main_window as mw  # noqa: E402
from relayvsr_studio.app.i18n import set_language  # noqa: E402
from relayvsr_studio.app.settings import Settings, load_queue, queue_file, settings_file  # noqa: E402
from relayvsr_studio.bootstrap.envmgr import EnvironmentManager, EnvStatus  # noqa: E402

FAKE_WORKER = str(Path(__file__).with_name("fake_worker.py"))
GPUS = [
    {"index": 0, "name": "NVIDIA GeForce RTX 5070 Ti", "uuid": "GPU-1111", "total_gib": 16.0, "free_gib": 15.0},
    {"index": 1, "name": "NVIDIA GeForce RTX 5080", "uuid": "GPU-2222", "total_gib": 16.0, "free_gib": 16.0},
]


class FakeEnvironment(EnvironmentManager):
    """Ready engine whose worker is ``fake_worker.py``."""

    program = sys.executable
    extra: dict = {}
    starts = 0

    def worker_command(self):
        FakeEnvironment.starts += 1
        env = dict(os.environ, PYTHONUNBUFFERED="1", **self.extra)
        env.pop("RELAYVSR_GPU", None)
        if self.gpu:
            env["RELAYVSR_GPU"] = self.gpu
        return [self.program, FAKE_WORKER], env

    def status(self, timeout=120.0):
        return EnvStatus(mode="dev", python=sys.executable, exists=True, torch="fake", app_version=__version__)


@pytest.fixture(scope="session")
def application():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def answers(monkeypatch):
    """Message boxes answer by themselves; what they asked is recorded."""
    asked = []

    def box(kind, reply):
        def show(parent, title, text, *args, **kwargs):
            asked.append((kind, text))
            return reply

        return staticmethod(show)

    monkeypatch.setattr(QMessageBox, "question", box("question", QMessageBox.StandardButton.Yes))
    monkeypatch.setattr(QMessageBox, "information", box("information", QMessageBox.StandardButton.Ok))
    monkeypatch.setattr(QMessageBox, "warning", box("warning", QMessageBox.StandardButton.Ok))
    return asked


@pytest.fixture
def window(application, answers, tmp_path, monkeypatch):
    set_language("en")
    monkeypatch.setattr(FakeEnvironment, "program", sys.executable)
    monkeypatch.setattr(FakeEnvironment, "extra", {})
    monkeypatch.setattr(FakeEnvironment, "starts", 0)
    models = tmp_path / "models" / "x4"
    models.mkdir(parents=True)
    for name in ("flash.safetensors", "wan.safetensors"):
        (models / name).write_bytes(b"\0" * 1_100_000)
    created = []

    def create(inputs=("a.mp4", "b.mp4"), gpus=None, settings=None, **environment):
        FakeEnvironment.extra = {key: str(value) for key, value in environment.items()}
        if gpus is not None:
            FakeEnvironment.extra["FAKE_GPUS"] = json.dumps(gpus)
        settings = settings or Settings()
        settings.models_dir, settings.env_dir = str(tmp_path / "models"), str(tmp_path / "env")
        settings.preview, settings.language, settings.output_dir = False, "en", str(tmp_path / "out")
        (tmp_path / "out").mkdir(exist_ok=True)
        win = mw.MainWindow(settings, FakeEnvironment(tmp_path / "env"))
        created.append(win)
        paths = []
        for name in inputs:
            path = tmp_path / name
            path.write_bytes(b"x")
            paths.append(str(path))
        if paths:
            win.add_paths(paths)
        assert pump(lambda: win.env_status is not None and win.gpu is not None, 10), "the engine did not answer the probe"
        return win

    yield create
    for win in created:
        win.shutdown()


def pump(condition=None, seconds=5.0):
    """Run the event loop until ``condition`` holds (or for ``seconds``)."""
    app = QApplication.instance()
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        if condition is not None and condition():
            return True
        time.sleep(0.005)
    return condition is None


def statuses(win):
    return [job.status for job in win.jobs]


# ------------------------------------------------------------------ queue


def test_queue_runs_to_the_end(window, tmp_path):
    win = window()
    win.start_queue()
    assert pump(lambda: statuses(win) == ["done", "done"], 15), statuses(win)
    pump(seconds=0.2)
    assert win.current is None and win.start_button.isEnabled() and not win.cancel_button.isEnabled()
    assert win.jobs[0].output == tmp_path / "out" / "a_relayvsr_x4.mp4" and win.jobs[0].output.exists()
    assert "audio converted to AAC" in win.progress_label.text()
    assert load_queue() == []  # finished jobs are not carried over


def test_pause_after_current_can_be_continued(window):
    """The queue used to stop with Start disabled: the remaining files could not be started any more."""
    win = window()
    win.start_queue()
    assert pump(lambda: win.current is not None)
    win.pause_check.setChecked(True)
    assert pump(lambda: win.jobs[0].status == "done", 10)
    pump(seconds=0.3)
    assert statuses(win) == ["done", "waiting"] and win.current is None
    assert win.start_button.isEnabled() and not win.cancel_button.isEnabled() and not win.pause_check.isChecked()
    win.start_queue()
    assert pump(lambda: statuses(win) == ["done", "done"], 10)


def test_cancel_does_not_kill_the_next_job(window):
    """The watchdog armed by a cancel used to kill whatever job was running 20 s later."""
    win = window(inputs=("long1.mp4", "long2.mp4"), FAKE_DT=0.01)
    win.client.cancel_timeout_ms = 400
    logged = []
    win.client.log_line.connect(logged.append)
    win.start_queue()
    assert pump(lambda: win.jobs[0].progress > 0)
    win.cancel_current()
    assert pump(lambda: statuses(win) == ["cancelled", "running"]), statuses(win)
    pump(seconds=1.2)  # well past the watchdog of the first job
    assert statuses(win) == ["cancelled", "running"], (statuses(win), win.jobs[1].error)
    assert not any("killing" in line for line in logged)
    assert FakeEnvironment.starts == 1


def test_job_that_ignores_cancel_is_killed_and_the_queue_goes_on(window, tmp_path):
    win = window(inputs=("stuck.mp4", "b.mp4"))
    win.client.cancel_timeout_ms = 300
    win.start_queue()
    assert pump(lambda: win.jobs[0].progress > 0)
    temporary = [Path(name) for name in win.jobs[0].temporary]
    assert temporary and temporary[0].exists()
    win.cancel_current()
    assert pump(lambda: win.jobs[0].status != "running", 10)
    assert win.jobs[0].status == "cancelled" and win.jobs[0].error is None  # the user cancelled it; it did not "fail"
    assert not temporary[0].exists()  # the killed engine could not clean up, so the window did
    assert pump(lambda: win.jobs[1].status == "done", 15), statuses(win)  # a fresh engine process took the next file
    assert FakeEnvironment.starts == 2


def test_engine_crash_fails_one_job_not_the_queue(window):
    win = window(inputs=("crash.mp4", "b.mp4", "c.mp4"))
    win.start_queue()
    assert pump(lambda: win.jobs[0].status == "failed", 10), statuses(win)
    assert "exited unexpectedly" in win.jobs[0].error
    leftover = win.jobs[0].output.with_name(f".relayvsr-fake-{win.jobs[0].output.stem}.mp4")
    assert not leftover.exists()
    assert pump(lambda: statuses(win) == ["failed", "done", "done"], 20), statuses(win)
    assert pump(lambda: win.start_button.isEnabled(), 2)


def test_failed_job_is_reported_and_the_queue_goes_on(window):
    win = window(inputs=("fail.mp4", "b.mp4"))
    win.start_queue()
    assert pump(lambda: statuses(win) == ["failed", "done"], 15), statuses(win)
    assert "no video stream" in win.jobs[0].error
    assert win.progress.maximum() == 1000  # not left in the "unknown length" busy state


def test_engine_that_cannot_start_fails_the_jobs_instead_of_hanging(window, monkeypatch):
    win = window()
    win.client.stop()
    monkeypatch.setattr(FakeEnvironment, "program", str(Path(sys.executable).with_name("no-such-python")))
    win.start_queue()
    assert pump(lambda: statuses(win) == ["failed", "failed"], 40), statuses(win)
    assert win.jobs[0].error == "Engine could not be started" and pump(lambda: win.start_button.isEnabled(), 2)


def test_closing_keeps_the_interrupted_job_and_removes_its_files(window, answers):
    """0.3.0 promised that the file being processed is listed again; it was dropped from the saved queue."""
    win = window(inputs=("long.mp4", "b.mp4", "c.mp4"))
    win.start_queue()
    assert pump(lambda: win.jobs[0].progress > 0)
    temporary = Path(win.jobs[0].temporary[0])
    assert temporary.exists()
    win.close()
    assert any(kind == "question" and "still running" in text for kind, text in answers)
    win.shutdown()
    assert [Path(name).name for name in load_queue()] == ["long.mp4", "b.mp4", "c.mp4"]
    assert not temporary.exists() and not win.client.is_running()
    assert json.loads(settings_file().read_text(encoding="utf-8"))["window_geometry"]

    restored = mw.MainWindow(Settings.load(), FakeEnvironment(), check_environment=False)
    assert [job.input.name for job in restored.jobs] == ["long.mp4", "b.mp4", "c.mp4"] and statuses(restored) == ["waiting"] * 3
    restored.shutdown()


def test_pause_and_resume_buttons(window):
    win = window(inputs=("long.mp4",))
    win.start_queue()
    assert pump(lambda: win.jobs[0].progress > 0)
    win.pause_button.click()
    assert win.pause_button.text() == "Resume"
    pump(seconds=0.2)
    frozen = win.jobs[0].progress
    pump(seconds=0.3)
    assert win.jobs[0].progress == frozen
    win.pause_button.click()
    assert pump(lambda: win.jobs[0].progress > frozen)
    assert "1:01:40" in win.progress_label.text()  # an ETA of 3700 s reads as hours:minutes:seconds


# ------------------------------------------------------------------ GPU selection


def test_gpu_choice_is_offered_only_with_several_cards(window):
    one = window(inputs=(), gpus=GPUS[:1])
    assert one.gpu_combo.count() == 2 and not one.model_form.isRowVisible(one.gpu_combo)
    two = window(inputs=(), gpus=GPUS)
    assert two.model_form.isRowVisible(two.gpu_combo)
    assert [two.gpu_combo.itemText(i) for i in range(3)] == ["Auto (default GPU)", "0: NVIDIA GeForce RTX 5070 Ti (16 GB)", "1: NVIDIA GeForce RTX 5080 (16 GB)"]
    assert two.gpu_combo.currentIndex() == 0 and "5070 Ti" in two.gpu_label.text()


def test_choosing_a_gpu_restarts_the_engine_on_that_card(window):
    win = window(inputs=("a.mp4",), gpus=GPUS)
    assert FakeEnvironment.starts == 1
    win.gpu_combo.setCurrentIndex(2)
    win.gpu_combo.activated.emit(2)  # what a click on the entry does
    assert win.settings.gpu == "GPU-2222" and win.settings.gpu_name == "NVIDIA GeForce RTX 5080"
    assert json.loads(settings_file().read_text(encoding="utf-8"))["gpu"] == "GPU-2222"
    assert pump(lambda: FakeEnvironment.starts == 2 and win.gpu and "5080" in win.gpu.get("name", ""), 10)
    assert "GPU 1" in win.gpu_label.text() and "5080" in win.gpu_label.text()
    assert win.gpu_combo.currentIndex() == 2
    win.start_queue()
    assert pump(lambda: statuses(win) == ["done"], 10)
    assert FakeEnvironment.starts == 2  # the job ran in the process that was started for that card

    again = window(inputs=(), gpus=GPUS, settings=Settings.load())
    assert again.gpu_combo.currentIndex() == 2 and "5080" in again.gpu_label.text()  # remembered across restarts


def test_gpu_change_during_a_job_waits_for_it(window):
    win = window(inputs=("long.mp4",), gpus=GPUS, FAKE_DT=0.005)
    win.start_queue()
    assert pump(lambda: win.jobs[0].progress > 0)
    win.gpu_combo.setCurrentIndex(2)
    win.gpu_combo.activated.emit(2)
    pump(seconds=0.3)
    assert win.jobs[0].status == "running" and FakeEnvironment.starts == 1 and win._restart_pending
    win.cancel_current()
    assert pump(lambda: FakeEnvironment.starts == 2 and win.gpu and "5080" in win.gpu.get("name", ""), 10)


def test_removed_card_falls_back_to_automatic(window):
    settings = Settings()
    settings.gpu, settings.gpu_name = "GPU-9999", "NVIDIA GeForce RTX 3090"
    win = window(inputs=(), gpus=GPUS, settings=settings)
    assert win.settings.gpu == "" and win.gpu_combo.currentIndex() == 0 and win.envmgr.gpu is None
    assert "RTX 3090" in win.log_view.toPlainText()


def test_card_that_cannot_be_started_falls_back_to_automatic(window):
    """If CUDA does not come up on the chosen card, the engine is restarted on the default card (once)."""
    win = window(inputs=("a.mp4",), gpus=GPUS, FAKE_BROKEN_GPU="GPU-2222")
    win.gpu_combo.setCurrentIndex(2)
    win.gpu_combo.activated.emit(2)
    assert pump(lambda: FakeEnvironment.starts == 3 and win.gpu and win.gpu.get("available"), 10)  # start, chosen card, default card
    assert win.settings.gpu == "" and win.envmgr.gpu is None and win.gpu_combo.currentIndex() == 0
    assert "5070 Ti" in win.gpu_label.text() and "could not be used" in win.log_view.toPlainText()
    assert json.loads(settings_file().read_text(encoding="utf-8"))["gpu"] == ""
    pump(seconds=0.5)
    assert FakeEnvironment.starts == 3  # no restart loop
    win.start_queue()
    assert pump(lambda: statuses(win) == ["done"], 10)


# ------------------------------------------------------------------ environment dialog


def test_setup_dialog_is_reused_and_validates_folders(window, answers, tmp_path):
    from relayvsr_studio.paths import default_env_dir

    win = window(inputs=())
    dialog = win.open_setup()
    assert win.open_setup() is dialog  # not a second window on top of the first

    dialog.env_dir_edit.setText("")  # an empty field used to become the current directory
    dialog.apply_paths()
    assert win.settings.env_dir == str(default_env_dir()) and dialog.env_dir_edit.text() == str(default_env_dir())

    documents = tmp_path / "Documents"
    documents.mkdir()
    (documents / "thesis.docx").write_text("x")
    for bad in ("relative/folder", str(documents)):
        dialog.env_dir_edit.setText(bad)
        dialog.apply_paths()
        assert win.settings.env_dir == str(default_env_dir()), bad
    assert sum(kind == "warning" for kind, _ in answers) == 2

    empty = tmp_path / "engine-here"
    dialog.env_dir_edit.setText(str(empty))
    dialog.apply_paths()
    assert win.settings.env_dir == str(empty) and win.envmgr.env_dir == empty


def test_environment_is_not_touched_while_a_job_runs(window, answers, tmp_path):
    win = window(inputs=("long.mp4",))
    environment = tmp_path / "env"
    (environment / "Scripts").mkdir(parents=True)
    (environment / "pyvenv.cfg").write_text("home = x")
    dialog = win.open_setup()
    win.start_queue()
    assert pump(lambda: win.jobs[0].progress > 0)
    dialog.remove_environment()
    dialog.install()
    assert (environment / "pyvenv.cfg").exists() and win.jobs[0].status == "running"
    assert [kind for kind, text in answers if "running job" in text] == ["information", "information"]
    win.cancel_current()
    assert pump(lambda: win.current is None)
    dialog.remove_environment()  # now it may go, and the engine process is stopped first
    assert not environment.exists() and not win.client.is_running()


def test_remove_environment_refuses_a_shared_folder(window, answers, tmp_path):
    win = window(inputs=())
    shared = tmp_path / "env"
    (shared / "Scripts").mkdir(parents=True)
    (shared / "pyvenv.cfg").write_text("home = x")
    (shared / "family-photos").mkdir()
    win.open_setup().remove_environment()
    assert (shared / "family-photos").is_dir() and (shared / "pyvenv.cfg").exists()
    assert any(kind == "warning" and "family-photos" in text for kind, text in answers)


# ------------------------------------------------------------------ small things


def test_eta_format():
    assert [mw.format_eta(s) for s in (0, 59.9, 61, 3599, 3600, 86399)] == ["0:00", "0:59", "1:01", "59:59", "1:00:00", "23:59:59"]


def test_only_one_instance_holds_the_lock(application):
    from relayvsr_studio.app.main import _lock_single_instance

    first = _lock_single_instance()
    assert first is not None and _lock_single_instance() is None
    first.unlock()
    again = _lock_single_instance()
    assert again is not None
    again.unlock()


def test_self_test_runs_in_a_fresh_process(tmp_path):
    """What the installer build runs on the frozen bundle."""
    report = tmp_path / "report.txt"
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    result = subprocess.run([sys.executable, "-m", "relayvsr_studio.app.main", "--self-test", str(report)], env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, report.read_text(encoding="utf-8") if report.exists() else result.stderr
    assert report.read_text(encoding="utf-8").startswith(f"OK RelayVSR Studio {__version__}")
    assert not queue_file().exists()  # it works in its own temporary folder
