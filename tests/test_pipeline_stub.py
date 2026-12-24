"""The whole job path (decode -> stream -> resize -> encode -> audio -> move) with a stand-in for the models.

The real networks need a CUDA GPU and 10 GB of weights; everything around them does not. The stub
upscales with nearest-neighbour interpolation so the surrounding logic can be tested anywhere.
"""

import threading
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

av = pytest.importorskip("av")
pytest.importorskip("diffusers")

from conftest import audio_rms, first_times, make_clip, reference_rgb, stream_names  # noqa: E402

from relayvsr_studio.engine import media, pipeline  # noqa: E402
from relayvsr_studio.engine.geometry import RelayGeometry  # noqa: E402
from relayvsr_studio.engine.pipeline import Engine, JobCancelled, JobConfig, TimingTotals, output_aspect, output_size  # noqa: E402


class Span:
    alive = 0

    def __init__(self):
        Span.alive += 1

    def __del__(self):
        Span.alive -= 1

    def milliseconds(self):
        return 1.0


class StubStream:
    def __init__(self, scale, on_frame=None):
        self.scale, self.on_frame, self.keyframe_count = scale, on_frame, 0

    def plan(self, height, width):
        return [object()]

    def frames(self, packets):
        for packet in packets:
            if self.on_frame:
                self.on_frame(packet.index)
            self.keyframe_count += packet.index % 15 == 0
            rgb = packet.rgb.unsqueeze(0).float().div(127.5).sub(1.0)
            rgb = F.interpolate(rgb, scale_factor=self.scale, mode="nearest")
            yield SimpleNamespace(index=packet.index, rgb=rgb, timings=(("flash", Span()), ("flash_input", Span())))


class StubEngine(Engine):
    """Engine without a GPU: fixed plan, no weights, nearest-neighbour "model"."""

    def __init__(self, on_frame=None):
        super().__init__()
        self.on_frame = on_frame
        self.info = SimpleNamespace(index=0)
        self.unloaded = 0

    def plan(self, cfg, info_media):
        plan = SimpleNamespace(to_dict=lambda: {"wan_weights": "stub", "tiles": 1}, wan_weights="stub", block_offload=False)
        return plan, Path("wan"), Path("flash")

    def load(self, cfg, plan, wan_path, flash_path, emit):
        return SimpleNamespace(geometry=RelayGeometry(cfg.scale), device=torch.device("cpu"), dtype=torch.float32, flash=SimpleNamespace(detail=1.0))

    def _create_stream(self, cfg, models, plan):
        return StubStream(cfg.scale, self.on_frame)

    def unload(self):
        self.unloaded += 1


def run(engine, events=None, cancelled=None, paused=None, **options):
    events = [] if events is None else events
    config = JobConfig.from_dict({"scale": 2, "codec": "libx264", "preset": "ultrafast", "crf": 12, **options})
    return engine.run(config, events.append, cancelled, paused), events


def leftovers(folder):
    return sorted(p.name for p in folder.iterdir() if p.name.startswith("."))


def test_video_with_audio_end_to_end(tmp_path):
    source = make_clip(tmp_path / "in.mp4", acodec="aac")
    out = tmp_path / "out" / "result.mp4"
    result, events = run(StubEngine(), input=str(source), output=str(out), preview_every=8, preview_dir=str(tmp_path / "previews"))
    assert result.output == str(out) and out.exists()
    assert (result.frames, result.input_size, result.output_size) == (24, (64, 48), (128, 96))
    assert result.audio is True and result.audio_mode == "copy" and stream_names(out) == ["h264", "aac"]
    info = media.probe(out)
    assert (info.width, info.height, info.frames, info.fps) == (128, 96, 24, Fraction(12))
    assert leftovers(out.parent) == []  # neither the encode nor the remux left a temporary file
    kinds = [event["type"] for event in events]
    assert kinds.count("preview") == 3 and kinds[-1] == "done"
    files = next(event for event in events if event["type"] == "files")["temporary"]
    assert len(files) == 2 and all(Path(name).name.startswith(".") and Path(name).parent == out.parent for name in files)
    progress = [event for event in events if event["type"] == "progress"]
    assert progress[-1]["frame"] == 24 and progress[-1]["total"] == 24
    assert result.timings_ms == {"flash": 24.0, "flash_input": 24.0}


def test_colours_and_tags_through_the_whole_job(tmp_path):
    """SD source upscaled to HD: converted from BT.601 to BT.709 on the way, so players show the same colour."""
    colour = (192, 32, 64)
    source = make_clip(tmp_path / "sd.mp4", frames=4, size=(640, 360), solid=colour, colorspace="ITU601", crf="0")
    out = tmp_path / "hd.mp4"
    run(StubEngine(), input=str(source), output=str(out), crf=0)
    assert media.probe(out).height == 720
    shown = reference_rgb(out, 40, 40)
    # Two 8-bit YUV round trips leave a few levels of rounding; the wrong matrix was 18 levels off: (206, 50, 63).
    assert max(abs(a - b) for a, b in zip(shown, colour)) <= 5, shown
    with av.open(str(out)) as container:
        assert next(container.decode(video=0)).colorspace == 1


def test_frame_range_keeps_matching_audio(tmp_path):
    source = make_clip(tmp_path / "in.mp4", frames=120, acodec="aac")  # 10 s
    out = tmp_path / "part.mp4"
    result, _ = run(StubEngine(), input=str(source), output=str(out), start_frame=48, max_frames=24)
    assert result.frames == 24 and result.audio_mode == "copy"  # a start frame used to drop the audio
    with av.open(str(out)) as container:
        audio = container.streams.audio[0]
        assert float(audio.duration * audio.time_base) == pytest.approx(2.0, abs=0.15)
    times = first_times(out)
    assert abs(times["audio"] - times["video"]) < 0.06


def test_transport_stream_and_unstorable_audio(tmp_path):
    source = make_clip(tmp_path / "in.ts", vcodec="mpeg2video", acodec="mp2", container_options={"output_ts_offset": "50"})
    out = tmp_path / "ts.mp4"
    result, _ = run(StubEngine(), input=str(source), output=str(out))
    times = first_times(out)
    assert result.audio_mode == "copy" and abs(times["audio"] - times["video"]) < 0.06
    pcm = make_clip(tmp_path / "in.avi", vcodec="mpeg4", acodec="pcm_s16le")
    out = tmp_path / "pcm.mp4"
    result, _ = run(StubEngine(), input=str(pcm), output=str(out))
    assert result.audio_mode == "aac" and stream_names(out) == ["h264", "aac"] and audio_rms(out) > 0.1


def test_rotated_and_anamorphic_sources(tmp_path):
    portrait = make_clip(tmp_path / "phone.mp4", frames=6, rotation=-90)
    out = tmp_path / "phone_x2.mp4"
    result, _ = run(StubEngine(), input=str(portrait), output=str(out))
    assert result.input_size == (48, 64) and result.output_size == (96, 128)
    info = media.probe(out)
    assert (info.width, info.height, info.rotation) == (96, 128, 0)  # upright pixels, no rotation flag needed
    dvd = make_clip(tmp_path / "dvd.mp4", frames=6, size=(72, 48), sample_aspect=Fraction(32, 27))
    out = tmp_path / "dvd_x2.mp4"
    run(StubEngine(), input=str(dvd), output=str(out))
    assert media.probe(out).sample_aspect == Fraction(32, 27)


def test_cancel_removes_temporary_files(tmp_path):
    source = make_clip(tmp_path / "in.mp4", acodec="aac")
    out = tmp_path / "out.mp4"
    state = {"cancel": False}
    engine = StubEngine(on_frame=lambda index: state.update(cancel=index >= 5))
    with pytest.raises(JobCancelled):
        run(engine, input=str(source), output=str(out), cancelled=lambda: state["cancel"])
    assert not out.exists() and leftovers(tmp_path) == []


def test_cancel_before_the_first_frame(tmp_path):
    source = make_clip(tmp_path / "in.mp4", frames=3)
    with pytest.raises(JobCancelled):
        run(StubEngine(), input=str(source), output=str(tmp_path / "out.mp4"), cancelled=lambda: True)
    assert leftovers(tmp_path) == []


def test_encoder_failure_fails_the_job_and_cleans_up(tmp_path, monkeypatch):
    source = make_clip(tmp_path / "in.mp4")

    def broken(self, rgb):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(media.PyAVVideoWriter, "_write", broken)
    outcome = {}

    def job():
        try:
            run(StubEngine(), input=str(source), output=str(tmp_path / "out.mp4"))
        except Exception as error:  # noqa: BLE001
            outcome["error"] = error

    thread = threading.Thread(target=job, daemon=True)
    thread.start()
    thread.join(30)
    assert not thread.is_alive(), "the job hung instead of failing"
    assert "No space left on device" in str(outcome["error"])
    assert leftovers(tmp_path) == [] and not (tmp_path / "out.mp4").exists()


def test_finished_video_is_kept_when_it_cannot_be_moved(tmp_path, monkeypatch):
    source = make_clip(tmp_path / "in.mp4", frames=6)
    out = tmp_path / "out.mp4"

    def refuse(finished, destination):
        raise PermissionError(13, "destination folder is read-only")

    monkeypatch.setattr(media, "move_into_place", refuse)
    with pytest.raises(OSError, match="It was kept as") as failure:
        run(StubEngine(), input=str(source), output=str(out))
    kept = Path(str(failure.value).rsplit("It was kept as ", 1)[1].rstrip("."))
    assert kept.exists() and media.probe(kept).frames == 6  # the encode survives the failed move


def test_locked_output_is_saved_under_another_name(tmp_path, monkeypatch):
    import os

    source = make_clip(tmp_path / "in.mp4", frames=6)
    out = tmp_path / "out.mp4"
    out.write_bytes(b"open in a player")
    real = os.replace

    def replace(src, dst):
        if os.fspath(dst) == os.fspath(out):
            raise PermissionError(13, "in use")
        return real(src, dst)

    monkeypatch.setattr(media.os, "replace", replace)
    monkeypatch.setattr(media.time, "sleep", lambda seconds: None)
    result, _ = run(StubEngine(), input=str(source), output=str(out), overwrite=True)
    assert result.output == str(tmp_path / "out_1.mp4") and media.probe(result.output).frames == 6
    assert out.read_bytes() == b"open in a player"


def test_pause_releases_and_resumes(tmp_path, monkeypatch):
    source = make_clip(tmp_path / "in.mp4")
    state = {"paused": False, "frames": 0}

    def on_frame(index):
        state["frames"] = index
        if index == 4:
            state["paused"] = True
            threading.Timer(0.4, lambda: state.update(paused=False)).start()

    monkeypatch.setattr(pipeline, "query_memory", lambda index=0: (1 << 40, 1 << 40))
    result, events = run(StubEngine(on_frame=on_frame), input=str(source), output=str(tmp_path / "out.mp4"), paused=lambda: state["paused"])
    stages = [event["stage"] for event in events if event["type"] == "stage"]
    assert "paused" in stages and "resumed" in stages and stages.index("paused") < stages.index("resumed")
    assert result.frames == 24


def test_cancel_while_paused_unloads_the_models(tmp_path, monkeypatch):
    source = make_clip(tmp_path / "in.mp4")
    state = {"paused": False, "cancel": False}

    def on_frame(index):
        if index == 3:
            state["paused"] = True
            threading.Timer(0.3, lambda: state.update(cancel=True)).start()

    monkeypatch.setattr(pipeline, "query_memory", lambda index=0: (1 << 40, 1 << 40))
    engine = StubEngine(on_frame=on_frame)
    with pytest.raises(JobCancelled):
        run(engine, input=str(source), output=str(tmp_path / "out.mp4"), paused=lambda: state["paused"], cancelled=lambda: state["cancel"])
    assert engine.unloaded == 1 and leftovers(tmp_path) == []


def test_single_image_and_png_sequence(tmp_path):
    from conftest import pattern
    from PIL import Image

    photo = tmp_path / "photo.png"
    Image.fromarray(pattern(0)).save(photo)
    result, _ = run(StubEngine(), input=str(photo), output=str(tmp_path / "photo_x2.png"))
    assert Image.open(result.output).size == (128, 96) and result.frames == 1
    source = make_clip(tmp_path / "in.mp4", frames=5)
    folder = tmp_path / "frames"
    result, _ = run(StubEngine(), input=str(source), output=str(folder), output_format="png")
    assert sorted(p.name for p in folder.iterdir()) == [f"frame_{i:06d}.png" for i in range(5)]


def test_timing_spans_are_not_kept_for_the_whole_job():
    """A two-hour video yields about a million spans (each holding two CUDA events on a GPU)."""
    Span.alive = 0
    totals = TimingTotals(lag=64)
    for _ in range(5000):
        totals.add((("flash", Span()), ("flash_input", Span())))
        assert Span.alive <= 64 + 2
    assert totals.finish() == {"flash": 5000.0, "flash_input": 5000.0} and Span.alive == 0


def test_timing_spans_never_wait_for_the_gpu():
    """A span whose GPU work is still queued is left alone until it is ready (or the job is over)."""

    class Event:
        def __init__(self):
            self.done = False

        def query(self):
            return self.done

    class GpuSpan:
        cuda = True

        def __init__(self):
            self.end = Event()

        def milliseconds(self):
            assert self.end.done, "read before the GPU finished: this call would have blocked"
            return 2.0

    totals = TimingTotals(lag=4)
    spans = [GpuSpan() for _ in range(12)]
    for span in spans:
        totals.add((("flash", span),))
    assert totals.totals == {} and len(totals.pending) == 12  # nothing ready: nothing read
    for span in spans[:6]:
        span.end.done = True
    totals.add(())
    assert totals.totals == {"flash": 12.0} and len(totals.pending) == 6
    for span in spans[6:]:
        span.end.done = True
    assert totals.finish() == {"flash": 24.0} and not totals.pending


def test_output_size_and_aspect():
    cfg = JobConfig(input="a", output="b")
    assert output_size(cfg, 480, 720, 4) == (1920, 2880)
    assert output_size(JobConfig(input="a", output="b", fit_short_side=1080), 480, 720, 4) == (1080, 1620)
    assert output_size(JobConfig(input="a", output="b", output_width=1921), 1080, 1920, 2) == (1080, 1920)  # even sizes for video
    assert output_size(JobConfig(input="a", output="b", output_width=1921, output_format="png"), 1080, 1920, 2) == (1081, 1921)
    assert output_aspect(Fraction(1), 480, 720, 1080, 1920) == 1  # square pixels stay square, as before
    assert output_aspect(Fraction(32, 27), 480, 720, 1920, 2880) == Fraction(32, 27)  # uniform scale keeps the aspect
    assert output_aspect(Fraction(32, 27), 480, 720, 1080, 1620) == Fraction(32, 27)
    assert output_aspect(Fraction(32, 27), 480, 720, 1080, 1920) == 1  # explicit 16:9 frame: square pixels again
