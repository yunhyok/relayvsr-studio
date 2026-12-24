"""Video / image I/O: prefetching decoder, asynchronous encoders, audio remux.

Decoding and encoding run on worker threads so the GPU never waits for FFmpeg. Output
is written to a temporary file and moved into place after the source audio has been
muxed back in.

Frames reach the model the way a player shows them: the display rotation of phone clips
is applied and YUV is converted with the matrix the source declares (BT.709 for untagged
HD, BT.601 for untagged SD, which is the rule players apply). Outputs are converted with
the matrix that belongs to their size and carry the matching colour tags, so every player
shows the colours of the source.
"""

from __future__ import annotations

import heapq
import logging
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import torch
from av.video.reformatter import VideoReformatter
from PIL import Image, ImageOps

log = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_SUFFIXES = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".ts", ".mts", ".m2ts", ".wmv", ".flv", ".mpg", ".mpeg", ".gif"}
MP4_FAMILY = {".mp4", ".m4v", ".mov"}

# libavutil values (AVColorSpace / AVColorPrimaries / AVColorTransferCharacteristic / AVColorRange).
_SPC_BT709, _SPC_UNSPECIFIED, _SPC_SMPTE170M = 1, 2, 6
_PRI_BT709, _PRI_SMPTE170M = 1, 6
_TRC_BT709, _TRC_SMPTE170M, _TRC_PQ, _TRC_HLG = 1, 6, 16, 18
_RANGE_LIMITED = 1


def is_hd(width: int, height: int) -> bool:
    """Players read video without colour tags as BT.709 when it is HD and as BT.601 otherwise."""
    return width >= 1280 or height > 576


def quarter_turns(rotation) -> int:
    """Counter-clockwise quarter turns that bring a decoded frame upright (0 for angles off the 90 degree grid)."""
    try:
        turns = float(rotation or 0) / 90.0
    except (TypeError, ValueError):
        return 0
    if abs(turns - round(turns)) > 0.05:
        return 0
    return int(round(turns)) % 4


def _clean_aspect(value) -> Fraction:
    """A usable pixel aspect ratio; anything missing or nonsensical counts as square pixels."""
    try:
        aspect = Fraction(value).limit_denominator(10_000)
    except (TypeError, ValueError, ZeroDivisionError):
        return Fraction(1)
    return aspect if Fraction(1, 20) <= aspect <= 20 else Fraction(1)


@dataclass
class MediaInfo:
    path: str
    kind: str  # "video" | "image" | "image_dir"
    width: int  # upright size (display rotation applied)
    height: int
    fps: Fraction | None
    frames: int  # best-effort count (0 if unknown)
    duration: float
    has_audio: bool
    codec: str = ""
    audio_codec: str = ""
    rotation: int = 0  # degrees the decoder output is turned counter-clockwise to stand upright
    sample_aspect: Fraction = Fraction(1)  # pixel aspect ratio of the upright frame (1 = square pixels)
    start: float = 0.0  # container start time in seconds
    video_start: float = 0.0  # presentation time of the first video frame in seconds
    hdr: bool = False  # PQ / HLG transfer: processed as SDR, colours will look flat

    def to_dict(self) -> dict:
        data = dict(self.__dict__)
        data["fps"] = float(self.fps) if self.fps else None
        data["sample_aspect"] = [self.sample_aspect.numerator, self.sample_aspect.denominator]
        return data


def is_image_input(path: Path) -> bool:
    return path.is_dir() or path.suffix.lower() in IMAGE_SUFFIXES


def _natural_key(path: Path) -> list:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path.name.lower())]


def image_files(folder: Path) -> list[Path]:
    """Images of a sequence folder in natural order (frame2 before frame10)."""
    return sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES), key=_natural_key)


def _open_image(path: Path) -> Image.Image:
    """RGB image with its EXIF orientation applied."""
    with Image.open(path) as image:
        upright = ImageOps.exif_transpose(image)
        return (upright if upright is not None else image).convert("RGB")


def _first_frame(container, stream):
    try:
        return next(container.decode(stream), None)
    except (av.FFmpegError, ValueError, OSError):
        return None


def probe(path: str | Path, fps_override: str | float | None = None) -> MediaInfo:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_dir():
        files = image_files(path)
        if not files:
            raise ValueError(f"No images found in {path}")
        width, height = _open_image(files[0]).size
        fps = Fraction(str(fps_override)) if fps_override else None
        return MediaInfo(str(path), "image_dir", width, height, fps, len(files), len(files) / float(fps) if fps else 0.0, False)
    if path.suffix.lower() in IMAGE_SUFFIXES:
        width, height = _open_image(path).size
        return MediaInfo(str(path), "image", width, height, None, 1, 0.0, False)
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("Input has no video stream.")
        stream = container.streams.video[0]
        fps = Fraction(str(fps_override)) if fps_override else (stream.average_rate or stream.guessed_rate or stream.base_rate)
        duration = float(container.duration / av.time_base) if container.duration else 0.0
        if not duration and stream.duration and stream.time_base:
            duration = float(stream.duration * stream.time_base)
        frames = int(stream.frames or 0)
        if not frames and fps and duration:
            frames = int(round(duration * float(fps)))
        audio = container.streams.audio[0] if container.streams.audio else None
        width, height = stream.width, stream.height
        aspect = _clean_aspect(stream.sample_aspect_ratio or 1)
        start = float(container.start_time / av.time_base) if container.start_time is not None else 0.0
        codec = stream.codec_context.name
        audio_codec = audio.codec_context.name if audio is not None and audio.codec_context is not None else ""
        # The first frame tells how the picture has to be turned and when it is shown.
        first = _first_frame(container, stream)
        turns = quarter_turns(first.rotation) if first is not None else 0
        if turns % 2:
            width, height, aspect = height, width, 1 / aspect
        video_start = float(first.time) if first is not None and first.time is not None else start
        hdr = first is not None and first.color_trc in (_TRC_PQ, _TRC_HLG)
        return MediaInfo(
            str(path),
            "video",
            width,
            height,
            Fraction(fps) if fps else None,
            frames,
            duration,
            audio is not None,
            codec,
            audio_codec,
            rotation=turns * 90,
            sample_aspect=aspect,
            start=start,
            video_start=video_start,
            hdr=hdr,
        )


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------


class _FrameConverter:
    """Decoded frame -> upright uint8 RGB array, converted with the matrix a player would use."""

    def __init__(self) -> None:
        self._reformatter = VideoReformatter()

    def __call__(self, frame: av.VideoFrame) -> np.ndarray:
        options = {}
        pixel_format = frame.format
        yuv = not pixel_format.is_rgb and not pixel_format.has_palette and len(pixel_format.components) >= 3
        if yuv and frame.colorspace == _SPC_UNSPECIFIED:
            # swscale would assume BT.601 for everything; untagged HD is BT.709 in practice.
            options["src_colorspace"] = "ITU709" if is_hd(frame.width, frame.height) else "ITU601"
        rgb = self._reformatter.reformat(frame, format="rgb24", **options).to_ndarray()
        turns = quarter_turns(frame.rotation)
        return np.rot90(rgb, turns) if turns else rgb


def _to_tensor(rgb: np.ndarray, pin: bool) -> torch.Tensor:
    tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).contiguous()
    if pin:
        try:
            tensor = tensor.pin_memory()
        except RuntimeError:
            pass
    return tensor


def iter_frames(path: str | Path, *, start_frame: int = 0, max_frames: int | None = None, prefetch: int = 24, pin_memory: bool = True):
    """Yield uint8 CHW tensors; decoding happens on a background thread."""
    path = Path(path)
    if start_frame < 0 or (max_frames is not None and max_frames < 1):
        raise ValueError("Require start_frame >= 0 and max_frames >= 1.")
    sentinel = object()
    buffer: queue.Queue = queue.Queue(maxsize=max(1, prefetch))
    stop = threading.Event()
    error: list[BaseException] = []

    def images():
        files = image_files(path) if path.is_dir() else [path]
        for file in files[start_frame:]:
            yield np.array(_open_image(file))  # a copy: PIL hands out read-only memory

    def video():
        convert = _FrameConverter()
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            for index, frame in enumerate(container.decode(stream)):
                if index >= start_frame:  # frames before the range are decoded but not converted
                    yield convert(frame)

    def producer():
        count = 0
        try:
            source = images() if is_image_input(path) else video()
            for rgb in source:
                if stop.is_set():
                    break
                buffer.put(_to_tensor(rgb, pin_memory))
                count += 1
                if max_frames is not None and count >= max_frames:
                    break
        except BaseException as exc:  # noqa: BLE001 - forwarded to the consumer
            error.append(exc)
        finally:
            buffer.put(sentinel)

    thread = threading.Thread(target=producer, name="relayvsr-decode", daemon=True)
    thread.start()
    produced = 0
    try:
        while True:
            item = buffer.get()
            if item is sentinel:
                break
            produced += 1
            yield item
    finally:
        stop.set()
        # Drain so the producer can exit.
        while thread.is_alive():
            try:
                buffer.get_nowait()
            except queue.Empty:
                thread.join(timeout=0.05)
    if error:
        raise error[0]
    if produced == 0:
        raise ValueError("No frames were decoded from the requested input range.")


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------


@dataclass
class EncodeSettings:
    codec: str = "libx264"  # libx264 | libx265 | h264_nvenc | hevc_nvenc | av1_nvenc | png
    crf: int = 18
    preset: str = "fast"
    pix_fmt: str = "yuv420p"
    threads: int = 0  # 0 = auto
    ffmpeg_path: str | None = None  # external ffmpeg for NVENC (or when forced)
    use_external_ffmpeg: bool = False
    extra_args: tuple[str, ...] = ()


def find_ffmpeg(explicit: str | None = None) -> str | None:
    if explicit and Path(explicit).is_file():
        return explicit
    return shutil.which("ffmpeg")


def pyav_encoder_available(name: str) -> bool:
    try:
        av.codec.Codec(name, "w")
        return True
    except Exception:  # noqa: BLE001
        return False


def available_encoders(ffmpeg_path: str | None = None) -> dict[str, list[str]]:
    """Encoder names grouped by backend."""
    names = ["libx264", "libx265", "h264_nvenc", "hevc_nvenc", "av1_nvenc", "libsvtav1", "libaom-av1"]
    result = {"pyav": [n for n in names if pyav_encoder_available(n)], "ffmpeg": []}
    ffmpeg = find_ffmpeg(ffmpeg_path)
    if ffmpeg:
        try:
            out = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=15, creationflags=_no_window()).stdout
            result["ffmpeg"] = [n for n in names if f" {n} " in out]
        except (OSError, subprocess.SubprocessError):
            pass
    return result


def _no_window() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def _is_hevc(codec: str) -> bool:
    return codec in ("libx265", "hevc_nvenc", "hevc")


def _even_pix_fmt(pix_fmt: str, height: int, width: int) -> str:
    return "yuv444p" if pix_fmt == "yuv420p" and (height % 2 or width % 2) else pix_fmt


class _AsyncWriterBase:
    """GPU frame -> pinned host copy on a side stream -> encoder thread."""

    def __init__(self, queue_size: int = 12):
        self.queue_size = queue_size
        self.copy_stream = torch.cuda.Stream() if torch.cuda.is_available() else None
        self.frames = 0
        self.closed = False
        self._error: BaseException | None = None
        self._queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self._thread = threading.Thread(target=self._loop, name="relayvsr-encode", daemon=True)
        self._thread.start()

    def _loop(self):
        while True:
            item = self._queue.get()
            if item is None:
                break
            if self._error is not None:
                continue  # keep emptying the queue: submit() and close() must never block on a dead encoder
            pixels, event = item
            try:
                if event is not None:
                    event.synchronize()
                self._write(pixels.numpy())
            except BaseException as exc:  # noqa: BLE001 - reported by the next submit() / close()
                self._error = exc

    def _write(self, rgb: np.ndarray) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def _raise_if_failed(self) -> None:
        if self._error is not None:
            raise RuntimeError(f"Encoder failed: {self._error}") from self._error

    def submit(self, pixels: torch.Tensor) -> None:
        """``pixels``: uint8 HWC tensor (GPU or CPU)."""
        self._raise_if_failed()
        if self.closed:
            raise RuntimeError("Encoder is closed.")
        if pixels.is_cuda and self.copy_stream is not None:
            host = torch.empty(pixels.shape, dtype=torch.uint8, device="cpu", pin_memory=True)
            self.copy_stream.wait_stream(torch.cuda.current_stream(pixels.device))
            with torch.cuda.stream(self.copy_stream):
                host.copy_(pixels, non_blocking=True)
                pixels.record_stream(self.copy_stream)
                event = torch.cuda.Event()
                event.record(self.copy_stream)
            self._queue.put((host, event))
        else:
            self._queue.put((pixels.cpu().contiguous(), None))
        self.frames += 1

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._queue.put(None)
        self._thread.join()
        try:
            self._finish()
        except BaseException as exc:  # noqa: BLE001
            if self._error is None:  # otherwise the first failure is the one worth reporting
                self._error = exc
        self._raise_if_failed()

    def _finish(self) -> None:  # pragma: no cover - abstract
        raise NotImplementedError


class PyAVVideoWriter(_AsyncWriterBase):
    def __init__(self, path: str | Path, fps: Fraction, settings: EncodeSettings, queue_size: int = 12, *, sample_aspect: Fraction | None = None):
        self.path = Path(path)
        self.fps = Fraction(fps)
        self.settings = settings
        self.sample_aspect = _clean_aspect(sample_aspect or 1)
        self.container = None
        self.stream = None
        self.frames_written = 0
        self._reformatter = VideoReformatter()
        self._convert: dict = {}
        super().__init__(queue_size)

    def _open(self, height: int, width: int) -> None:
        self.container = av.open(str(self.path), mode="w")
        codec = self.settings.codec
        self.stream = self.container.add_stream(codec, rate=self.fps)
        self.stream.width, self.stream.height = width, height
        pix_fmt = _even_pix_fmt(self.settings.pix_fmt, height, width)
        self.stream.pix_fmt = pix_fmt
        self.stream.time_base = 1 / self.fps
        context = self.stream.codec_context
        self._convert = {"format": pix_fmt}
        if not av.VideoFormat(pix_fmt).is_rgb:
            # Convert with the matrix that belongs to the output size and say so in the stream:
            # untagged BT.601 at HD size is shown with BT.709 by players, which shifts the colours.
            hd = is_hd(width, height)
            self._convert.update(dst_colorspace="ITU709" if hd else "ITU601", dst_color_range="MPEG")
            context.colorspace = _SPC_BT709 if hd else _SPC_SMPTE170M
            context.color_primaries = _PRI_BT709 if hd else _PRI_SMPTE170M
            context.color_trc = _TRC_BT709 if hd else _TRC_SMPTE170M
            context.color_range = _RANGE_LIMITED
        if self.sample_aspect != 1:
            context.sample_aspect_ratio = self.sample_aspect
        options = {}
        threads = self.settings.threads or min(16, os.cpu_count() or 4)
        if codec in ("libx264", "libx265"):
            options.update({"crf": str(self.settings.crf), "preset": self.settings.preset})
            if codec == "libx265":
                options["x265-params"] = f"log-level=warning:pools={threads}"
            else:
                context.thread_count = threads
        elif codec.endswith("_nvenc"):
            options.update({"preset": "p5", "tune": "hq", "rc": "vbr", "cq": str(self.settings.crf)})
        if _is_hevc(codec) and self.path.suffix.lower() in MP4_FAMILY:
            context.codec_tag = "hvc1"  # Apple players do not open HEVC tagged hev1
        self.stream.options = options

    def _write(self, rgb: np.ndarray) -> None:
        h, w = rgb.shape[:2]
        if self.container is None:
            self._open(h, w)
        frame = self._reformatter.reformat(av.VideoFrame.from_ndarray(rgb, format="rgb24"), **self._convert)
        frame.pts = self.frames_written
        frame.time_base = 1 / self.fps
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        self.frames_written += 1

    def _finish(self) -> None:
        if self.container is None:
            return
        try:
            if self.stream is not None and self._error is None:
                for packet in self.stream.encode():
                    self.container.mux(packet)
        finally:
            self.container.close()


class FfmpegPipeWriter(_AsyncWriterBase):
    """Pipe raw RGB frames to an external ffmpeg (hardware encoders, audio in one pass)."""

    def __init__(
        self,
        path: str | Path,
        fps: Fraction,
        settings: EncodeSettings,
        *,
        audio_source: str | None = None,
        audio_skip: float = 0.0,
        sample_aspect: Fraction | None = None,
        queue_size: int = 12,
    ):
        self.path = Path(path)
        self.fps = Fraction(fps)
        self.settings = settings
        self.audio_source = audio_source
        self.audio_skip = max(0.0, float(audio_skip or 0.0))  # seconds of source audio before the first video frame
        self.sample_aspect = _clean_aspect(sample_aspect or 1)
        self.process: subprocess.Popen | None = None
        self._stderr = bytearray()
        self._stderr_thread: threading.Thread | None = None
        self.ffmpeg = find_ffmpeg(settings.ffmpeg_path)
        if not self.ffmpeg:
            raise FileNotFoundError("ffmpeg executable not found for external encoding.")
        super().__init__(queue_size)

    def command(self, height: int, width: int) -> list[str]:
        s = self.settings
        pix_fmt = _even_pix_fmt(s.pix_fmt, height, width)
        hd = is_hd(width, height)
        matrix, tag = ("bt709", "bt709") if hd else ("bt601", "smpte170m")
        cmd = [
            self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(self.fps), "-i", "pipe:0",
        ]
        if self.audio_source:
            if self.audio_skip > 0.01:
                cmd += ["-ss", f"{self.audio_skip:.3f}"]
            cmd += ["-i", self.audio_source, "-map", "0:v:0", "-map", "1:a?", "-c:a", "copy", "-shortest"]
        filters = [f"scale=out_color_matrix={matrix}:out_range=tv"]
        if self.sample_aspect != 1:
            filters.append(f"setsar={self.sample_aspect.numerator}/{self.sample_aspect.denominator}")
        codec = s.codec
        cmd += ["-vf", ",".join(filters), "-c:v", codec, "-pix_fmt", pix_fmt]
        cmd += ["-colorspace", tag, "-color_primaries", tag, "-color_trc", tag, "-color_range", "tv"]
        if codec in ("libx264", "libx265"):
            cmd += ["-crf", str(s.crf), "-preset", s.preset]
            if codec == "libx265":
                cmd += ["-x265-params", "log-level=warning"]
        elif codec.endswith("_nvenc"):
            cmd += ["-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", str(s.crf), "-b:v", "0"]
        elif codec in ("libsvtav1", "libaom-av1"):
            cmd += ["-crf", str(s.crf)]
        if _is_hevc(codec) and self.path.suffix.lower() in MP4_FAMILY:
            cmd += ["-tag:v", "hvc1"]
        cmd += list(s.extra_args)
        if self.path.suffix.lower() in MP4_FAMILY:
            cmd += ["-movflags", "+faststart"]
        return [*cmd, str(self.path)]

    def _open(self, height: int, width: int) -> None:
        self.process = subprocess.Popen(self.command(height, width), stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_no_window())
        # Read stderr while encoding: a full pipe would stall ffmpeg, and with it this writer.
        self._stderr_thread = threading.Thread(target=self._drain_stderr, name="relayvsr-ffmpeg-log", daemon=True)
        self._stderr_thread.start()

    def _drain_stderr(self) -> None:
        assert self.process is not None and self.process.stderr is not None
        try:
            for chunk in iter(lambda: self.process.stderr.read1(65536), b""):
                self._stderr += chunk
                del self._stderr[:-16384]  # the end of the log is what explains a failure
        except (OSError, ValueError):
            pass

    def _failure(self, what: str) -> str:
        assert self.process is not None
        try:
            code = self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            code = self.process.wait()
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=5)
        detail = bytes(self._stderr).decode(errors="replace").strip()[-2000:]
        return f"{what} (exit code {code}): {detail or 'no message'}"

    def _write(self, rgb: np.ndarray) -> None:
        if self.process is None:
            self._open(*rgb.shape[:2])
        assert self.process is not None and self.process.stdin is not None
        try:
            self.process.stdin.write(memoryview(np.ascontiguousarray(rgb)).cast("B"))
        except OSError as error:  # ffmpeg quit: its own message says why
            raise RuntimeError(self._failure("ffmpeg stopped while encoding")) from error

    def _finish(self) -> None:
        if self.process is None:
            return
        assert self.process.stdin is not None
        try:
            self.process.stdin.close()
        except OSError:
            pass
        if self._error is not None:  # already failed: do not wait for an encode nobody needs
            if self.process.poll() is None:
                self.process.kill()
            self.process.wait()
            return
        code = self.process.wait()
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=5)
        if code != 0:
            raise RuntimeError(self._failure("ffmpeg failed"))


class ImageSequenceWriter(_AsyncWriterBase):
    def __init__(self, folder: str | Path, pattern: str = "frame_{:06d}.png", queue_size: int = 12):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.pattern = pattern
        self.index = 0
        super().__init__(queue_size)

    def _write(self, rgb: np.ndarray) -> None:
        Image.fromarray(rgb).save(self.folder / self.pattern.format(self.index))
        self.index += 1

    def _finish(self) -> None:
        return None


# ---------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------

_AAC_RATES = {8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 64000, 88200, 96000}
_AAC_LAYOUTS = {"mono": 96_000, "stereo": 192_000, "5.1": 384_000}


def _copy_allowed(codec: str, suffix: str) -> bool:
    """False for audio that MP4 can only hold in sample entries most players do not read."""
    if suffix in (".mp4", ".m4v"):
        return not (codec.startswith("pcm_") or codec == "vorbis")
    return True


def _clone_stream(output, template):
    """Add a stream that receives ``template``'s packets unchanged."""
    try:
        # opaque: reuse the decoder's codec object; AV1 has no encoder under its decoder's name.
        return output.add_stream_from_template(template, opaque=True)
    except TypeError:  # PyAV without the ``opaque`` argument
        return output.add_stream_from_template(template)


class _CopyTrack:
    converted = False

    def __init__(self, output, stream, offset: float, limit: float | None):
        self.stream = _clone_stream(output, stream)
        self.offset, self.limit = offset, limit
        self.done = False

    def packets(self, packet):
        if packet.dts is None or packet.pts is None:
            return
        base = packet.time_base
        start = float(packet.pts * base) - self.offset
        length = float(packet.duration * base) if packet.duration else 0.0
        if self.offset and start < -2 * length:
            return  # before the first video frame (a packet of lead-in is kept for the decoder)
        if self.limit is not None and start >= self.limit:
            self.done = True
            return
        if self.offset:
            shift = round(self.offset / base)
            packet.pts -= shift
            packet.dts -= shift
        packet.stream = self.stream
        yield start, packet

    def flush(self):
        return ()


class _AacTrack:
    """Decode a source audio stream and encode it as AAC (for codecs the container cannot hold)."""

    converted = True

    def __init__(self, output, stream, offset: float, limit: float | None):
        context = stream.codec_context
        if context is None:
            raise ValueError("audio stream cannot be decoded")
        rate = int(context.sample_rate or 48000)
        channels = context.layout.nb_channels if context.layout is not None else 2
        layout = {1: "mono", 2: "stereo", 6: "5.1"}.get(channels, "stereo")  # anything unusual is mixed down to stereo
        self.stream = output.add_stream("aac", rate=rate if rate in _AAC_RATES else 48000)
        self.stream.codec_context.layout = layout
        self.stream.codec_context.bit_rate = _AAC_LAYOUTS[layout]
        self.offset, self.limit = offset, limit
        self.done = False
        self._clock = 0.0  # end of the last decoded frame, for frames without a timestamp
        self._last = 0.0

    def packets(self, packet):
        try:
            frames = packet.decode()
        except av.FFmpegError as error:  # a damaged packet costs a few milliseconds of sound, not the track
            log.debug("Skipping undecodable audio packet: %s", error)
            return
        for frame in frames:
            base = frame.time_base or Fraction(1, frame.sample_rate)
            if frame.pts is None:
                frame.pts = round(self._clock / base)
            start = float(frame.pts * base) - self.offset
            length = frame.samples / frame.sample_rate
            self._clock = start + self.offset + length
            if start + length <= 0:
                continue
            if self.limit is not None and start >= self.limit:
                self.done = True
                return
            frame.pts -= round(self.offset / base)
            yield from self._stamped(self.stream.encode(frame))

    def flush(self):
        yield from self._stamped(self.stream.encode(None))

    def _stamped(self, packets):
        for packet in packets:
            if packet.dts is not None:
                self._last = float(packet.dts * packet.time_base)
            yield self._last, packet


def _video_packets(container, stream, target):
    for packet in container.demux(stream):
        if packet.dts is None:
            continue
        when = float(packet.dts * packet.time_base)
        packet.stream = target
        yield when, packet


def _audio_packets(container, tracks: dict):
    streams = [stream for stream in container.streams.audio if stream.index in tracks]
    for packet in container.demux(streams):
        track = tracks.get(packet.stream.index)
        if track is None:
            continue
        if track.done:
            if all(other.done for other in tracks.values()):
                break  # past the end of a trimmed job: no need to read the rest of the source
            continue
        yield from track.packets(packet)
    for track in tracks.values():
        yield from track.flush()


def _mux_with_pyav(source: Path, video: Path, destination: Path, max_duration: float | None, video_start: float, *, convert_all: bool) -> str:
    suffix = destination.suffix.lower()
    with av.open(str(video)) as vin, av.open(str(source)) as ain, av.open(str(destination), mode="w") as out:
        vstream = vin.streams.video[0]
        vout = _clone_stream(out, vstream)
        if vstream.codec_context is not None and _is_hevc(vstream.codec_context.name) and suffix in MP4_FAMILY:
            vout.codec_context.codec_tag = "hvc1"  # a plain copy would fall back to hev1
        aspect = _clean_aspect(vstream.sample_aspect_ratio or 1)
        if aspect != 1:
            vout.codec_context.sample_aspect_ratio = aspect  # MP4 keeps it outside the codec parameters a copy carries
        tracks: dict[int, _CopyTrack | _AacTrack] = {}
        for stream in ain.streams.audio:
            codec = stream.codec_context.name if stream.codec_context is not None else ""
            track = None
            if codec and not convert_all and _copy_allowed(codec, suffix):
                try:
                    track = _CopyTrack(out, stream, video_start, max_duration)
                except (ValueError, av.FFmpegError):
                    track = None  # the container has no place for this codec
            if track is None and codec:
                track = _AacTrack(out, stream, video_start, max_duration)
            if track is not None:
                tracks[stream.index] = track
        if not tracks:
            raise ValueError("no usable audio stream")
        # Write both inputs in timestamp order so sound and picture of the same moment sit together in the file.
        for _, packet in heapq.merge(_video_packets(vin, vstream, vout), _audio_packets(ain, tracks), key=lambda item: item[0]):
            out.mux(packet)
        return "aac" if any(track.converted for track in tracks.values()) else "copy"


def _mux_with_ffmpeg(ffmpeg: str, source: Path, video: Path, destination: Path, max_duration: float | None, skip: float, hevc: bool) -> str:
    for audio_args, mode in ((["-c:a", "copy"], "copy"), (["-c:a", "aac", "-b:a", "192k"], "aac")):
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(video)]
        if skip > 0.01:
            cmd += ["-ss", f"{skip:.3f}"]
        cmd += ["-i", str(source), "-map", "0:v:0", "-map", "1:a?", "-c:v", "copy", *audio_args]
        if max_duration:
            cmd += ["-t", f"{max_duration:.3f}"]
        if destination.suffix.lower() in MP4_FAMILY:
            cmd += (["-tag:v", "hvc1"] if hevc else []) + ["-movflags", "+faststart"]
        try:
            subprocess.run([*cmd, str(destination)], check=True, capture_output=True, timeout=6 * 3600, creationflags=_no_window())
            return mode
        except (OSError, subprocess.SubprocessError) as error:
            log.warning("ffmpeg audio remux (%s) failed: %s", mode, error)
            destination.unlink(missing_ok=True)
    return "none"


def staging_path(destination: str | Path) -> Path:
    """Where a remux is written before it replaces ``destination`` (same folder, so the swap is a rename)."""
    destination = Path(destination)
    return destination.with_name(f".{destination.stem}.muxing{destination.suffix}")


def remux_with_audio(
    source: str | Path,
    video: str | Path,
    staging: str | Path,
    *,
    ffmpeg_path: str | None = None,
    max_duration: float | None = None,
    video_start: float | None = None,
) -> str:
    """Write ``video`` plus the audio of ``source`` to ``staging``.

    ``video_start`` is the source time of the first encoded frame; audio is shifted by it, so
    sources that do not start at zero (transport streams) and trimmed jobs stay in sync.

    Returns ``"copy"`` when every audio stream was copied unchanged, ``"aac"`` when at least one
    had to be converted because the container cannot hold its codec, and ``"none"`` when no
    audio could be added. ``video`` is deleted on success and left alone on ``"none"``.
    """
    source, video, staging = Path(source), Path(video), Path(staging)
    try:
        with av.open(str(source)) as src:
            has_audio = bool(src.streams.audio)
            source_start = float(src.start_time / av.time_base) if src.start_time is not None else 0.0
            if has_audio and video_start is None:
                first = _first_frame(src, src.streams.video[0]) if src.streams.video else None
                video_start = float(first.time) if first is not None and first.time is not None else source_start
        with av.open(str(video)) as encoded:
            hevc = bool(encoded.streams.video) and _is_hevc(encoded.streams.video[0].codec_context.name)
    except (OSError, ValueError, av.FFmpegError) as error:
        log.warning("Audio remux skipped: %s", error)
        return "none"
    if not has_audio:
        return "none"
    video_start = float(video_start or 0.0)
    for convert_all in (False, True):
        try:
            mode = _mux_with_pyav(source, video, staging, max_duration, video_start, convert_all=convert_all)
            video.unlink(missing_ok=True)
            return mode
        except Exception as error:  # noqa: BLE001 - next attempt: convert everything, then ffmpeg
            log.warning("Audio remux (%s) failed: %s", "AAC" if convert_all else "stream copy", error)
            staging.unlink(missing_ok=True)
    ffmpeg = find_ffmpeg(ffmpeg_path)
    if ffmpeg:
        mode = _mux_with_ffmpeg(ffmpeg, source, video, staging, max_duration, max(0.0, video_start - source_start), hevc)
        if mode != "none":
            video.unlink(missing_ok=True)
            return mode
    log.warning("Writing the video without audio.")
    return "none"


def mux_audio(source: str | Path, video: str | Path, destination: str | Path, *, ffmpeg_path: str | None = None, max_duration: float | None = None) -> bool:
    """Move ``video`` to ``destination`` with the audio of ``source``. True when the output has audio."""
    staging = staging_path(destination)
    mode = remux_with_audio(source, video, staging, ffmpeg_path=ffmpeg_path, max_duration=max_duration)
    move_into_place(staging if mode != "none" else video, destination)
    return mode != "none"


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


def temporary_path(destination: str | Path, scratch_dir: str | Path | None = None) -> Path:
    """In-progress encode file: in the scratch folder when one is set, else next to the destination."""
    from ..paths import scratch_subdir

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    folder = scratch_subdir("encode", scratch_dir)
    if folder is not None:
        try:
            handle = tempfile.NamedTemporaryFile(prefix=".relayvsr-", suffix=destination.suffix or ".mp4", dir=folder, delete=False)
            handle.close()
            return Path(handle.name)
        except OSError:
            pass
    handle = tempfile.NamedTemporaryFile(prefix=".relayvsr-", suffix=destination.suffix or ".mp4", dir=destination.parent, delete=False)
    handle.close()
    return Path(handle.name)


def free_name(path: Path) -> Path:
    """``name_1.ext``, ``name_2.ext`` ... : the first name next to ``path`` that is not taken."""
    counter = 1
    while True:
        candidate = path.with_name(f"{path.stem}_{counter}{path.suffix}")
        if not candidate.exists():
            return candidate
        counter += 1


def _replace(source: Path, destination: Path, attempts: int = 4) -> None:
    """``os.replace`` that waits out the short locks virus scanners and indexers put on new files."""
    for attempt in range(attempts):
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.25)


def move_into_place(source: str | Path, destination: str | Path) -> Path:
    """Rename ``source`` to ``destination``; across drives copy to a ``.part`` file first, then rename.

    A destination that cannot be replaced (for example because a player has it open) does not
    cost the finished file: it is kept under the next free ``name_1.ext``. Returns the path written.
    """
    source, destination = Path(source), Path(destination)
    try:
        _replace(source, destination)
        return destination
    except OSError:
        if not source.exists():
            raise
    if destination.exists():  # same drive but the destination is locked: a rename to another name still works
        alternative = free_name(destination)
        try:
            os.replace(source, alternative)
            log.warning("%s is in use; the result was saved as %s.", destination.name, alternative.name)
            return alternative
        except OSError:
            pass  # another drive: copy below
    part = destination.with_name(f".{destination.name}.part")
    try:
        shutil.copyfile(source, part)
        try:
            _replace(part, destination)
            final = destination
        except OSError:
            final = free_name(destination)
            os.replace(part, final)
            log.warning("%s is in use; the result was saved as %s.", destination.name, final.name)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    try:
        source.unlink(missing_ok=True)
    except OSError as error:  # the result is in place; a leftover temporary file is not worth failing the job
        log.warning("Could not remove %s: %s", source, error)
    return final


def save_image(rgb: torch.Tensor, path: str | Path) -> None:
    Image.fromarray(rgb.cpu().numpy()).save(path)


__all__ = [
    "EncodeSettings",
    "FfmpegPipeWriter",
    "IMAGE_SUFFIXES",
    "ImageSequenceWriter",
    "MP4_FAMILY",
    "MediaInfo",
    "PyAVVideoWriter",
    "VIDEO_SUFFIXES",
    "available_encoders",
    "find_ffmpeg",
    "free_name",
    "image_files",
    "is_hd",
    "is_image_input",
    "iter_frames",
    "move_into_place",
    "mux_audio",
    "probe",
    "pyav_encoder_available",
    "quarter_turns",
    "remux_with_audio",
    "save_image",
    "staging_path",
    "temporary_path",
]
