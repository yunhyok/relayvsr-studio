"""Shared test helpers. Everything here runs on a CPU-only machine: clips are generated with PyAV."""

from __future__ import annotations

import os
import sys
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """No test may read or write the real application folder (settings, queue, logs)."""
    monkeypatch.setenv("RELAYVSR_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("RELAYVSR_GPU", raising=False)
    monkeypatch.delenv("RELAYVSR_SCRATCH", raising=False)


def script_command(script: Path, folder: Path) -> str:
    """Something executable that runs the Python ``script``: the script itself, or a .cmd launcher on Windows."""
    if os.name != "nt":
        return str(script)
    launcher = Path(folder) / f"{Path(script).stem}.cmd"
    launcher.write_text(f'@echo off\r\n"{sys.executable}" "{script}" %*\r\nexit /b %ERRORLEVEL%\r\n', encoding="utf-8")
    return str(launcher)


def pattern(index: int, height: int = 48, width: int = 64):
    """A frame that is different in every corner (so rotations are detectable) and changes over time."""
    import numpy as np

    frame = np.zeros((height, width, 3), np.uint8)
    frame[: height // 2, : width // 2] = (220, 40, 40)
    frame[: height // 2, width // 2 :] = (40, 200, 40)
    frame[height // 2 :, : width // 2] = (40, 40, 220)
    frame[height // 2 :, width // 2 :] = (index * 9) % 256
    return frame


def make_clip(
    path,
    *,
    frames: int = 24,
    rate: int = 12,
    size: tuple[int, int] = (64, 48),
    vcodec: str = "libx264",
    acodec: str | None = None,
    audio_rate: int = 44100,
    audio_bit_rate: int | None = None,
    rotation: int | None = None,
    sample_aspect: Fraction | None = None,
    container_options: dict | None = None,
    solid: tuple[int, int, int] | None = None,
    colorspace: str | None = None,  # "ITU709" / "ITU601": convert with this matrix; ``tag`` says whether to declare it
    tag: bool = True,
    crf: str = "12",
):
    """Write a small test clip with PyAV and return its path."""
    import av
    import numpy as np
    from av.video.reformatter import VideoReformatter

    width, height = size
    reformatter = VideoReformatter()
    with av.open(str(path), "w", options=container_options or {}) as container:
        video = container.add_stream(vcodec, rate=Fraction(rate))
        video.width, video.height, video.pix_fmt = width, height, "yuv420p"
        if vcodec == "libx264":
            video.options = {"crf": crf, "preset": "ultrafast"}
        if rotation is not None:
            video.set_display_rotation(rotation)
        if sample_aspect is not None:
            video.codec_context.sample_aspect_ratio = sample_aspect
        if colorspace and tag:
            video.codec_context.colorspace = 1 if colorspace == "ITU709" else 6
            video.codec_context.color_range = 1
        audio = None
        if acodec:
            audio = container.add_stream(acodec, rate=audio_rate)
            audio.codec_context.layout = "mono"
            if audio_bit_rate:
                audio.codec_context.bit_rate = audio_bit_rate
        for index in range(frames):
            image = pattern(index, height, width) if solid is None else np.full((height, width, 3), solid, np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            if colorspace:
                frame = reformatter.reformat(frame, format="yuv420p", dst_colorspace=colorspace, dst_color_range="MPEG")
                if not tag:
                    frame.colorspace = 2  # unspecified
            frame.pts = index
            frame.time_base = Fraction(1, rate)
            for packet in video.encode(frame):
                container.mux(packet)
        if audio is not None:
            t = np.arange(int(audio_rate * frames / rate)) / audio_rate
            samples = (0.25 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)[None, :]
            sound = av.AudioFrame.from_ndarray(samples, format="s16", layout="mono")
            sound.sample_rate = audio_rate
            sound.pts = 0
            for packet in audio.encode(sound):
                container.mux(packet)
            for packet in audio.encode(None):
                container.mux(packet)
        for packet in video.encode():
            container.mux(packet)
    return Path(path)


def stream_names(path) -> list[str]:
    import av

    with av.open(str(path)) as container:
        return [stream.codec_context.name for stream in container.streams]


def first_times(path) -> dict[str, float]:
    """Presentation time of the first packet of every stream type."""
    import av

    result: dict[str, float] = {}
    with av.open(str(path)) as probe:
        kinds = [(stream.index, stream.type) for stream in probe.streams]
    for index, kind in kinds:
        with av.open(str(path)) as container:
            first = next((float(p.pts * p.time_base) for p in container.demux(container.streams[index]) if p.pts is not None), None)
        if first is not None and kind not in result:
            result[kind] = first
    return result


def audio_rms(path) -> float:
    """Level of the first audio stream (0 for silence)."""
    import av
    import numpy as np

    total, count = 0.0, 0
    with av.open(str(path)) as container:
        for frame in container.decode(audio=0):
            data = frame.to_ndarray().astype(np.float64)
            if frame.format.name.startswith("s16"):
                data /= 32768
            total += float((data**2).sum())
            count += data.size
    return (total / max(count, 1)) ** 0.5


def reference_rgb(path, x: int = 10, y: int = 10) -> list[int]:
    """What a player shows for one pixel: the matrix from the colour tag, else BT.709 for HD and BT.601 for SD.

    Computed from the raw YUV samples with the textbook equations, independently of swscale.
    """
    import av
    import numpy as np

    with av.open(str(path)) as container:
        frame = next(container.decode(video=0))
        planes = [np.frombuffer(frame.planes[i], np.uint8).reshape(-1, frame.planes[i].line_size) for i in range(3)]
        yy, uu, vv = int(planes[0][y, x]), int(planes[1][y // 2, x // 2]), int(planes[2][y // 2, x // 2])
        matrix, full, width, height = frame.colorspace, frame.color_range == 2, frame.width, frame.height
    if matrix == 1:
        kr, kb = 0.2126, 0.0722
    elif matrix in (5, 6):
        kr, kb = 0.299, 0.114
    else:
        kr, kb = (0.2126, 0.0722) if (width >= 1280 or height > 576) else (0.299, 0.114)
    kg = 1 - kr - kb
    if full:
        luma, cb, cr = yy / 255, (uu - 128) / 255, (vv - 128) / 255
    else:
        luma, cb, cr = (yy - 16) / 219, (uu - 128) / 224, (vv - 128) / 224
    red = luma + 2 * (1 - kr) * cr
    blue = luma + 2 * (1 - kb) * cb
    green = (luma - kr * red - kb * blue) / kg
    return [round(255 * value) for value in (red, green, blue)]
