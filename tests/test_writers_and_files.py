"""Encoder threads and the final move: failures must be reported, never hang, and never cost the finished file."""

import os
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path

import pytest
import torch

pytest.importorskip("av")

from conftest import script_command  # noqa: E402

from relayvsr_studio.engine import media  # noqa: E402


@pytest.fixture
def fake_ffmpeg(tmp_path):
    """Path of an "ffmpeg" that floods its log and then copies its input or dies (see fake_ffmpeg.py)."""
    return script_command(Path(__file__).with_name("fake_ffmpeg.py"), tmp_path)


def run_with_deadline(function, seconds=20):
    """Run ``function`` on a thread; fail instead of hanging the test run when it deadlocks."""
    outcome = {}

    def target():
        try:
            outcome["value"] = function()
        except BaseException as error:  # noqa: BLE001
            outcome["error"] = error

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(seconds)
    assert not thread.is_alive(), "deadlock: the writer never returned"
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("value")


class SlowFailingWriter(media._AsyncWriterBase):
    """An encoder that is slower than the producer (full queue) and fails on its second frame."""

    def __init__(self):
        self.written = 0
        self.finished = False
        super().__init__(queue_size=4)

    def _write(self, rgb):
        self.written += 1
        time.sleep(0.05)
        if self.written == 2:
            raise OSError(28, "No space left on device")

    def _finish(self):
        self.finished = True


def test_encoder_failure_is_reported_instead_of_hanging():
    """Disk full while the queue is full used to block submit() and close() forever."""
    writer = SlowFailingWriter()
    frame = torch.zeros((8, 8, 3), dtype=torch.uint8)

    def produce():
        for _ in range(200):
            writer.submit(frame)

    with pytest.raises(RuntimeError, match="No space left on device"):
        run_with_deadline(produce)
    with pytest.raises(RuntimeError, match="No space left on device"):
        run_with_deadline(writer.close)
    assert writer.finished and writer.written == 2  # nothing is encoded after the failure
    run_with_deadline(writer.close)  # closing twice is harmless
    with pytest.raises(RuntimeError):
        writer.submit(frame)


def test_failure_while_finishing_is_reported(tmp_path):
    class FailsAtTheEnd(media._AsyncWriterBase):
        def _write(self, rgb):
            pass

        def _finish(self):
            raise OSError("cannot write the index")

    writer = FailsAtTheEnd()
    writer.submit(torch.zeros((4, 4, 3), dtype=torch.uint8))
    with pytest.raises(RuntimeError, match="cannot write the index"):
        writer.close()


def test_external_ffmpeg_log_cannot_stall_the_encode(tmp_path, monkeypatch, fake_ffmpeg):
    """ffmpeg's stderr is read while encoding; an unread pipe would block ffmpeg and with it the job."""
    monkeypatch.setenv("FAKE_FFMPEG", "ok")
    target = tmp_path / "out.mp4"
    settings = media.EncodeSettings(codec="h264_nvenc", crf=21, ffmpeg_path=fake_ffmpeg, use_external_ffmpeg=True)
    writer = media.FfmpegPipeWriter(target, Fraction(30000, 1001), settings, audio_source="in.ts", audio_skip=0.25, sample_aspect=Fraction(8, 9))
    frame = torch.zeros((480, 720, 3), dtype=torch.uint8)

    def encode():
        for _ in range(30):
            writer.submit(frame)
        writer.close()

    run_with_deadline(encode)
    assert int.from_bytes(target.read_bytes(), "little") == 30 * 480 * 720 * 3  # every frame arrived
    args = Path(str(target) + ".args").read_text(encoding="utf-8").split("\n")
    joined = " ".join(args)
    assert "-ss 0.250 -i in.ts" in joined  # audio aligned to the first video frame
    assert "scale=out_color_matrix=bt601:out_range=tv,setsar=8/9" in joined  # SD output: BT.601, anamorphic kept
    assert "-colorspace smpte170m" in joined and "-color_range tv" in joined
    assert "-movflags +faststart" in joined and "-b:v 0" in joined


def test_external_ffmpeg_failure_carries_its_message(tmp_path, monkeypatch, fake_ffmpeg):
    monkeypatch.setenv("FAKE_FFMPEG", "die")
    settings = media.EncodeSettings(codec="h264_nvenc", ffmpeg_path=fake_ffmpeg, use_external_ffmpeg=True)
    writer = media.FfmpegPipeWriter(tmp_path / "out.mkv", Fraction(24), settings)
    frame = torch.zeros((1080, 1920, 3), dtype=torch.uint8)

    def encode():
        for _ in range(60):
            writer.submit(frame)
        writer.close()

    with pytest.raises(RuntimeError, match="No capable devices found") as failure:
        run_with_deadline(encode)
    assert "exit code 187" in str(failure.value)
    with pytest.raises(RuntimeError):
        run_with_deadline(writer.close)


def test_external_ffmpeg_command_for_hd_hevc(tmp_path):
    settings = media.EncodeSettings(codec="hevc_nvenc", ffmpeg_path=sys.executable, use_external_ffmpeg=True)
    writer = media.FfmpegPipeWriter(tmp_path / "out.mp4", Fraction(24), settings)
    command = " ".join(writer.command(2160, 3840))
    writer.close()
    assert "scale=out_color_matrix=bt709:out_range=tv" in command and "setsar" not in command
    assert "-colorspace bt709 -color_primaries bt709 -color_trc bt709" in command and "-tag:v hvc1" in command
    mkv = media.FfmpegPipeWriter(tmp_path / "out.mkv", Fraction(24), settings)
    assert "movflags" not in " ".join(mkv.command(2160, 3840))  # not an option of the Matroska muxer
    mkv.close()


# ------------------------------------------------------------------ moving the result into place


def test_locked_destination_keeps_the_result_under_another_name(tmp_path, monkeypatch):
    """A destination that is open in a player cannot be replaced on Windows; hours of work must not be lost."""
    source, destination = tmp_path / ".relayvsr-tmp.mp4", tmp_path / "clip_x4.mp4"
    source.write_bytes(b"new")
    destination.write_bytes(b"old")
    (tmp_path / "clip_x4_1.mp4").write_bytes(b"taken")
    real = os.replace

    def replace(src, dst):
        if os.fspath(dst) == os.fspath(destination):
            raise PermissionError(13, "The process cannot access the file because it is being used by another process")
        return real(src, dst)

    monkeypatch.setattr(media.os, "replace", replace)
    monkeypatch.setattr(media.time, "sleep", lambda seconds: None)
    final = media.move_into_place(source, destination)
    assert final == tmp_path / "clip_x4_2.mp4" and final.read_bytes() == b"new"
    assert destination.read_bytes() == b"old" and not source.exists()
    assert not (tmp_path / ".clip_x4.mp4.part").exists()


def test_short_lock_on_the_new_file_is_waited_out(tmp_path, monkeypatch):
    """Virus scanners hold a freshly written file for a moment."""
    source, destination = tmp_path / "a.mp4", tmp_path / "b.mp4"
    source.write_bytes(b"data")
    real, calls = os.replace, []

    def replace(src, dst):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError(13, "sharing violation")
        return real(src, dst)

    monkeypatch.setattr(media.os, "replace", replace)
    monkeypatch.setattr(media.time, "sleep", lambda seconds: None)
    assert media.move_into_place(source, destination) == destination
    assert destination.read_bytes() == b"data" and len(calls) == 3


def test_move_across_drives_with_locked_destination(tmp_path, monkeypatch):
    source, destination = tmp_path / "scratch.mp4", tmp_path / "out.mp4"
    source.write_bytes(b"new")
    destination.write_bytes(b"old")
    real = os.replace

    def replace(src, dst):
        if os.fspath(src) == os.fspath(source):
            raise OSError(18, "Invalid cross-device link")  # the scratch folder is on another drive
        if os.fspath(dst) == os.fspath(destination):
            raise PermissionError(13, "in use")
        return real(src, dst)

    monkeypatch.setattr(media.os, "replace", replace)
    monkeypatch.setattr(media.time, "sleep", lambda seconds: None)
    final = media.move_into_place(source, destination)
    assert final == tmp_path / "out_1.mp4" and final.read_bytes() == b"new" and destination.read_bytes() == b"old"
    assert not source.exists() and not (tmp_path / ".out.mp4.part").exists()


def test_staging_path_is_a_hidden_sibling(tmp_path):
    staging = media.staging_path(tmp_path / "clip_x4.mp4")
    assert staging.parent == tmp_path and staging.name.startswith(".") and staging.suffix == ".mp4"
    assert media.free_name(tmp_path / "clip.mp4") == tmp_path / "clip_1.mp4"
