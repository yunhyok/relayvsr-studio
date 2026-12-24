"""Settings and translations (no display needed)."""

import ast
import json
import os
from pathlib import Path

import pytest

from relayvsr_studio import paths

APP = Path(__file__).resolve().parents[1] / "relayvsr_studio" / "app"


def test_settings_are_written_atomically_and_remember_the_gpu():
    from relayvsr_studio.app import settings

    stored = settings.Settings()
    stored.gpu, stored.gpu_name, stored.crf = "GPU-2222", "NVIDIA GeForce RTX 5080", 21
    stored.save()
    assert not settings.settings_file().with_suffix(".tmp").exists()
    loaded = settings.Settings.load()
    assert (loaded.gpu, loaded.gpu_name, loaded.crf) == ("GPU-2222", "NVIDIA GeForce RTX 5080", 21)

    # A crash while writing leaves the previous file intact (the new content goes to a temporary file first).
    real_replace = os.replace

    def crash(src, dst):
        raise OSError("power loss")

    os.replace = crash
    try:
        stored.crf = 30
        with pytest.raises(OSError):
            stored.save()
    finally:
        os.replace = real_replace
    assert settings.Settings.load().crf == 21
    assert json.loads(settings.settings_file().read_text(encoding="utf-8"))["gpu"] == "GPU-2222"

    settings.settings_file().write_text("{broken", encoding="utf-8")
    assert settings.Settings.load().gpu == ""  # a damaged file falls back to defaults instead of blocking the start


def test_every_interface_string_has_a_korean_translation():
    from relayvsr_studio.app import i18n

    used = set()
    for file in APP.glob("*.py"):
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "tr" and node.args:
                assert isinstance(node.args[0], ast.Constant), f"{file.name}: tr() needs a literal string"
                used.add(node.args[0].value)
    missing = sorted(text for text in used if text not in i18n.STRINGS["ko"])
    assert not missing, missing
    i18n.set_language("ko")
    assert i18n.tr("Queue") == "작업 목록" and i18n.tr("not in the table") == "not in the table"
    i18n.set_language("en")
    assert i18n.tr("Queue") == "Queue"


def test_stale_previews_are_cleaned(tmp_path):
    import time

    previews = paths.app_home() / "previews"
    old, new = previews / "job-old", previews / "job-new"
    for folder in (old, new):
        folder.mkdir(parents=True)
        (folder / "preview.jpg").write_bytes(b"x")
    stale = time.time() - 3 * 86400
    os.utime(old, (stale, stale))
    assert paths.clean_previews() == 1
    assert not old.exists() and new.exists()
