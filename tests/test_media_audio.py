"""Audio: the sound of the source must end up in the output, in sync, whatever container it came from."""

from fractions import Fraction

import pytest
import torch

av = pytest.importorskip("av")

from conftest import audio_rms, first_times, make_clip, pattern, stream_names  # noqa: E402

from relayvsr_studio.engine import media  # noqa: E402


@pytest.fixture(autouse=True)
def no_external_ffmpeg(monkeypatch):
    """Like a typical user machine: no ffmpeg on PATH, so only the built-in remux can save the audio."""
    monkeypatch.setattr(media, "find_ffmpeg", lambda explicit=None: None)


def encode(path, frames=24, rate=12, codec="libx264", size=(96, 128)):
    writer = media.PyAVVideoWriter(path, Fraction(rate), media.EncodeSettings(codec=codec, crf=30, preset="ultrafast" if codec.startswith("libx") else "fast"))
    for index in range(frames):
        writer.submit(torch.from_numpy(pattern(index, *size)))
    writer.close()
    return path


def remux(source, tmp_path, suffix=".mp4", **options):
    info = media.probe(source)
    video = encode(tmp_path / f"video{suffix}", frames=options.pop("frames", 24))
    staging = media.staging_path(tmp_path / f"final{suffix}")
    mode = media.remux_with_audio(source, video, staging, video_start=options.pop("video_start", info.video_start), **options)
    return mode, staging, video


def test_audio_keeps_sync_when_the_source_does_not_start_at_zero(tmp_path):
    """Transport streams (.ts/.mts/.m2ts) start at an arbitrary time; the new video starts at zero."""
    source = make_clip(tmp_path / "capture.ts", vcodec="mpeg2video", acodec="mp2", container_options={"output_ts_offset": "100"})
    info = media.probe(source)
    assert info.video_start == pytest.approx(100.0, abs=0.2)
    mode, final, video = remux(source, tmp_path)
    assert mode == "copy" and not video.exists()
    times = first_times(final)
    assert abs(times["audio"] - times["video"]) < 0.06, times  # was 100 s late
    with av.open(str(final)) as container:
        assert float(container.duration / av.time_base) == pytest.approx(2.0, abs=0.2)  # was 102 s long
    assert audio_rms(final) > 0.1


def test_remux_is_interleaved(tmp_path):
    """Sound and picture of the same moment must sit next to each other in the file."""
    source = make_clip(tmp_path / "long.mp4", frames=240, acodec="aac")  # 20 s
    mode, final, _ = remux(source, tmp_path, frames=240)
    assert mode == "copy"
    with av.open(str(final)) as container:
        packets = sorted((p.pos, p.stream.type, float(p.pts * p.time_base)) for p in container.demux() if p.pos is not None and p.pts is not None)
    last = {"video": None, "audio": None}
    worst = 0.0
    for _, kind, when in packets:
        other = "audio" if kind == "video" else "video"
        if last[other] is not None:
            worst = max(worst, abs(when - last[other]))
        last[kind] = when
    assert worst < 1.0, worst  # used to be the whole length of the clip


@pytest.mark.parametrize(
    ("name", "options", "mp4_mode", "mkv_mode"),
    [
        ("pcm.avi", {"vcodec": "mpeg4", "acodec": "pcm_s16le"}, "aac", "copy"),  # MP4 has no widely readable PCM
        ("wma.wmv", {"vcodec": "wmv2", "acodec": "wmav2", "audio_bit_rate": 128000}, "aac", None),
        ("adpcm.avi", {"vcodec": "mpeg4", "acodec": "adpcm_ms"}, "aac", None),
        ("aac.mp4", {"acodec": "aac"}, "copy", "copy"),
        ("ac3.mkv", {"acodec": "ac3"}, "copy", "copy"),
        ("flac.mkv", {"acodec": "flac"}, "copy", "copy"),
    ],
)
def test_audio_is_copied_or_converted_but_never_dropped(tmp_path, name, options, mp4_mode, mkv_mode):
    source = make_clip(tmp_path / name, **options)
    source_audio = stream_names(source)[1]
    for suffix, expected in ((".mp4", mp4_mode), (".mkv", mkv_mode)):
        mode, final, video = remux(source, tmp_path, suffix)
        assert mode != "none", "the output lost its audio"
        if expected:
            assert mode == expected
        names = stream_names(final)
        assert len(names) == 2 and names[1] == ("aac" if mode == "aac" else source_audio), names
        assert audio_rms(final) > 0.1  # a 440 Hz tone at 0.25: silence or noise would show
        times = first_times(final)
        assert abs(times["audio"] - times["video"]) < 0.08, times
        assert not video.exists() and [p.name for p in tmp_path.iterdir() if p.name.startswith(".") and p != final] == []
        final.unlink()


@pytest.mark.parametrize(("codec", "decoder", "tag"), [("libx265", "hevc", "hvc1"), ("libsvtav1", None, "av01"), ("libx264", "h264", "avc1")])
def test_every_video_codec_gets_its_audio_and_keeps_its_tag(tmp_path, codec, decoder, tag):
    if not media.pyav_encoder_available(codec):
        pytest.skip(f"{codec} not in this FFmpeg build")
    source = make_clip(tmp_path / "source.mp4", acodec="aac")
    video = encode(tmp_path / "video.mp4", codec=codec)
    final = tmp_path / "final.mp4"
    assert media.mux_audio(source, video, final), "audio was dropped"  # AV1 used to fail here, HEVC lost hvc1
    with av.open(str(final)) as container:
        stream = container.streams.video[0]
        assert len(container.streams.audio) == 1
        assert stream.codec_context.codec_tag == tag  # Apple players need hvc1
        if decoder:
            assert stream.codec_context.name == decoder
        assert sum(1 for _ in container.decode(stream)) == 24


def test_trimmed_jobs_get_the_matching_piece_of_audio(tmp_path):
    source = make_clip(tmp_path / "long.mp4", frames=120, acodec="aac")  # 10 s
    mode, final, _ = remux(source, tmp_path, frames=24, video_start=4.0, max_duration=2.0)  # frames 48..71
    assert mode == "copy"
    with av.open(str(final)) as container:
        audio = container.streams.audio[0]
        length = float(audio.duration * audio.time_base)
        assert length == pytest.approx(2.0, abs=0.1)
    times = first_times(final)
    assert abs(times["audio"] - times["video"]) < 0.06


def test_all_audio_streams_are_kept(tmp_path):
    import numpy as np

    path = tmp_path / "two.mkv"
    with av.open(str(path), "w") as container:
        video = container.add_stream("libx264", rate=Fraction(12))
        video.width, video.height, video.pix_fmt = 64, 48, "yuv420p"
        tracks = [container.add_stream("aac", rate=44100) for _ in range(2)]
        for track in tracks:
            track.codec_context.layout = "mono"
        for index in range(24):
            for packet in video.encode(av.VideoFrame.from_ndarray(pattern(index), format="rgb24")):
                container.mux(packet)
        samples = (0.25 * np.sin(2 * np.pi * 440 * np.arange(88200) / 44100) * 32767).astype(np.int16)[None, :]
        for track in tracks:
            sound = av.AudioFrame.from_ndarray(samples, format="s16", layout="mono")
            sound.sample_rate, sound.pts = 44100, 0
            for packet in [*track.encode(sound), *track.encode(None)]:
                container.mux(packet)
        for packet in video.encode():
            container.mux(packet)
    mode, final, _ = remux(path, tmp_path)
    assert mode == "copy" and stream_names(final) == ["h264", "aac", "aac"]


def test_no_audio_and_unreadable_sources(tmp_path):
    silent = make_clip(tmp_path / "silent.mp4")
    mode, final, video = remux(silent, tmp_path)
    assert mode == "none" and video.exists() and not final.exists()  # the caller moves the video itself
    destination = tmp_path / "out.mp4"
    assert media.mux_audio(silent, video, destination) is False
    assert destination.exists() and not video.exists()

    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    video = encode(tmp_path / "video2.mp4")
    assert media.remux_with_audio(broken, video, media.staging_path(tmp_path / "x.mp4")) == "none"  # used to raise AttributeError
    assert video.exists()


def test_everything_failing_leaves_the_video_untouched(tmp_path, monkeypatch):
    source = make_clip(tmp_path / "source.mp4", acodec="aac")
    video = encode(tmp_path / "video.mp4")
    size = video.stat().st_size

    def fail(*args, **kwargs):
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(media, "_mux_with_pyav", fail)
    staging = media.staging_path(tmp_path / "final.mp4")
    assert media.remux_with_audio(source, video, staging) == "none"
    assert video.stat().st_size == size and not staging.exists()
