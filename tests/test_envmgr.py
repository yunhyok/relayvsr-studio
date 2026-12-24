"""The managed engine environment: installing, upgrading and, above all, removing it safely."""

import json
import os
import shutil
import threading
from pathlib import Path

import pytest
from conftest import script_command

from relayvsr_studio.bootstrap import envmgr
from relayvsr_studio.bootstrap.envmgr import MARKER_NAME, EnvironmentManager, UnsafeEnvironmentError, parse_pins

FAKE_UV = Path(__file__).with_name("fake_uv.py")


def environment(folder: Path, marker: bool = False) -> Path:
    """What ``uv venv`` leaves in a folder."""
    for sub in ("Scripts", "Lib/site-packages/torch"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    (folder / "pyvenv.cfg").write_text("home = ...")
    (folder / ".gitignore").write_text("*")
    (folder / "CACHEDIR.TAG").write_text("Signature: 8a477f597d28d172789f06886806bc55")
    (folder / "Lib/site-packages/torch/torch_cuda.dll").write_bytes(b"x" * 100)
    if marker:
        (folder / MARKER_NAME).write_text("ours")
    return folder


# ------------------------------------------------------------------ removal


def test_remove_deletes_a_dedicated_environment(tmp_path):
    legacy = environment(tmp_path / "RelayVSRStudio" / "env")  # created by 0.3.1: no marker yet
    manager = EnvironmentManager(legacy)
    assert manager.foreign_entries() == []
    manager.remove()
    assert not legacy.exists()

    marked = environment(tmp_path / "engine", marker=True)
    (marked / "tcl").mkdir()  # whatever a package adds later: the marker says the whole folder is ours
    EnvironmentManager(marked).remove()
    assert not marked.exists()
    EnvironmentManager(tmp_path / "never-created").remove()  # nothing to do, no error


def test_remove_never_deletes_other_peoples_files(tmp_path):
    """The engine folder is chosen by the user. If it is D:\\Tools, removing the engine must not remove D:\\Tools."""
    tools = environment(tmp_path / "Tools")  # uv venv --allow-existing installed into an existing folder
    (tools / "my-project").mkdir()
    (tools / "my-project" / "thesis.docx").write_text("irreplaceable")
    (tools / "notes.txt").write_text("mine")
    manager = EnvironmentManager(tools)
    assert manager.foreign_entries() == ["my-project", "notes.txt"]
    with pytest.raises(UnsafeEnvironmentError, match="my-project"):
        manager.remove()
    assert (tools / "my-project" / "thesis.docx").read_text() == "irreplaceable" and (tools / "Scripts").is_dir()

    plain = tmp_path / "Documents"  # not an environment at all
    plain.mkdir()
    (plain / "letter.txt").write_text("keep")
    with pytest.raises(UnsafeEnvironmentError):
        EnvironmentManager(plain).remove()
    assert (plain / "letter.txt").exists()


def test_remove_refuses_home_and_working_directory(tmp_path, monkeypatch):
    """An emptied "engine folder" field used to mean the current directory."""
    work = environment(tmp_path / "work", marker=True)
    monkeypatch.chdir(work)
    with pytest.raises(UnsafeEnvironmentError, match="not a dedicated engine folder"):
        EnvironmentManager(Path(".")).remove()
    assert (work / "pyvenv.cfg").exists()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: work))
    with pytest.raises(UnsafeEnvironmentError):
        EnvironmentManager(work).remove()
    assert (work / "pyvenv.cfg").exists()


# ------------------------------------------------------------------ install / upgrade


@pytest.fixture
def fake_uv(tmp_path, monkeypatch):
    """A managed-mode manager whose ``uv`` is the recording stand-in."""
    home = tmp_path / "home"
    (home / "tools").mkdir(parents=True)
    if os.name == "nt":  # a script cannot be named uv.exe: hand out a launcher instead of placing it in tools/
        launcher = Path(script_command(FAKE_UV, tmp_path))
        monkeypatch.setattr(EnvironmentManager, "uv_executable", lambda self, download=True, progress=None: launcher)
    else:
        shutil.copy(FAKE_UV, home / "tools" / "uv")
    state = tmp_path / "uv-calls.json"
    monkeypatch.setenv("FAKE_UV_STATE", str(state))
    monkeypatch.setattr(EnvironmentManager, "dev_mode", staticmethod(lambda: False))
    monkeypatch.setattr(EnvironmentManager, "status", lambda self, timeout=120.0: envmgr.EnvStatus(mode="managed", python=str(self.python_executable()), exists=True, torch="2.10.0", app_version=envmgr.__version__))
    return lambda: json.loads(state.read_text()) if state.exists() else []


def test_install_into_a_new_folder_marks_it(tmp_path, fake_uv):
    target = tmp_path / "engine"
    manager = EnvironmentManager(target)
    steps = []
    manager.create(steps.append)
    calls = fake_uv()
    assert calls[0][:2] == ["venv", str(target)] and calls[1][:2] == ["pip", "install"] and "-r" in calls[1]
    assert (target / MARKER_NAME).is_file()
    assert [step["step"] for step in steps if step["type"] == "step"] == ["venv", "torch", "app", "done"]
    manager.remove()
    assert not target.exists()


def test_install_refuses_a_folder_with_other_files(tmp_path, fake_uv):
    target = tmp_path / "Videos"
    target.mkdir()
    (target / "holiday.mp4").write_bytes(b"x")
    with pytest.raises(UnsafeEnvironmentError, match="holiday.mp4"):
        EnvironmentManager(target).create()
    assert fake_uv() == [] and sorted(p.name for p in target.iterdir()) == ["holiday.mp4"]


def test_upgrade_replaces_only_packages_whose_pin_changed(tmp_path, fake_uv, monkeypatch):
    """The lock moved from the yanked av 18.1.0 to 18.1.1; an upgrade must not reinstall 3.5 GB for that."""
    target = tmp_path / "engine"
    manager = EnvironmentManager(target)
    manager.create()
    lock = parse_pins(manager.lock_file().read_text(encoding="utf-8"))
    installed = dict(lock, av="18.1.0")
    monkeypatch.setenv("FAKE_UV_FREEZE", "\n".join(f"{name}=={version}" for name, version in installed.items()))
    before = len(fake_uv())
    steps = []
    manager.create(steps.append, reinstall_app_only=True)
    new_calls = fake_uv()[before:]
    installs = [call for call in new_calls if call[:2] == ["pip", "install"]]
    assert len(installs) == 1 and f"av=={lock['av']}" in installs[0] and "--constraint" in installs[0]
    assert not any(part.startswith("torch==") for part in installs[0])  # nothing else is touched
    assert any(step.get("step") == "packages" for step in steps)

    monkeypatch.setenv("FAKE_UV_FREEZE", "\n".join(f"{name}=={version}" for name, version in lock.items()))
    before = len(fake_uv())
    manager.create(reinstall_app_only=True)
    assert [call for call in fake_uv()[before:] if call[:2] == ["pip", "install"]] == []  # already up to date


def test_upgrade_works_offline(tmp_path, fake_uv, monkeypatch):
    target = tmp_path / "engine"
    manager = EnvironmentManager(target)
    manager.create()
    monkeypatch.setenv("FAKE_UV_FREEZE", "av==18.1.0")
    monkeypatch.setenv("FAKE_UV_OFFLINE", "1")
    messages = []
    status = manager.create(messages.append, reinstall_app_only=True)  # must not raise
    assert status.ready and any("Could not update" in m.get("message", "") for m in messages)


def test_parse_pins_and_lock_file():
    pins = parse_pins("# comment\nHugging_Face.Hub==1.0  # note\ntorch==2.10.0+cu128\ncolorama==0.4.6 ; sys_platform == 'win32'\nnot a pin\n")
    assert pins == {"hugging-face-hub": "1.0", "torch": "2.10.0+cu128", "colorama": "0.4.6"}
    lock = parse_pins(EnvironmentManager().lock_file().read_text(encoding="utf-8"))
    assert lock["torch"].startswith("2.10.") and len(lock) > 30
    assert lock["av"] != "18.1.0", "av 18.1.0 was yanked from PyPI (memory corruption when decoding audio)"


def test_cancel_is_reported_as_cancel(tmp_path):
    import sys

    manager = EnvironmentManager(tmp_path / "env")
    threading.Timer(0.3, manager.cancel).start()
    with pytest.raises(InterruptedError):
        manager._run([sys.executable, "-c", "import time; time.sleep(30)"], None)


# ------------------------------------------------------------------ GPU selection


def test_worker_environment_carries_the_gpu_selection(tmp_path, monkeypatch):
    monkeypatch.delenv("RELAYVSR_GPU", raising=False)
    uuid = "GPU-22222222-aaaa-bbbb-cccc-000000000002"
    assert EnvironmentManager(tmp_path / "env", gpu=uuid).worker_command()[1]["RELAYVSR_GPU"] == uuid
    assert "RELAYVSR_GPU" not in EnvironmentManager(tmp_path / "env").worker_command()[1]
