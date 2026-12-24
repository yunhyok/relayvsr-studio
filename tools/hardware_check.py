"""Hardware smoke test for RelayVSR Studio.

Run it with the engine's Python on a machine with an NVIDIA GPU:

    <engine>\\Scripts\\python.exe hardware_check.py --source <checkout> --models-dir <models> --work <empty temp folder>

It drives the real engine worker (the process the GUI talks to) through a probe, a complete
job (hevc_nvenc, audio copy), a job that is paused, resumed and cancelled, a job after the
cancelled one, and a shutdown, and checks the files that come out. Everything it writes goes
to the work folder. It refuses to start while the GPU is busy.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path

COLOUR = (192, 32, 64)  # flat patch in the test clip; a wrong colour matrix shifts it by 15-20 levels
failures: list[str] = []
notes: list[str] = []


def check(condition: bool, text: str) -> bool:
    print(("  ok    " if condition else "  FAIL  ") + text, flush=True)
    if not condition:
        failures.append(text)
    return condition


# ----------------------------------------------------------------- GPU state (NVML only: no CUDA context)
def gpu_state(index: int) -> dict:
    import pynvml

    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
        name, uuid = pynvml.nvmlDeviceGetName(handle), pynvml.nvmlDeviceGetUUID(handle)
        return {
            "name": name.decode() if isinstance(name, bytes) else name,
            "uuid": uuid.decode() if isinstance(uuid, bytes) else uuid,
            "util": int(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu),
            "used_gib": memory.used / 2**30,
            "free_gib": memory.free / 2**30,
            "count": int(pynvml.nvmlDeviceGetCount()),
        }
    finally:
        pynvml.nvmlShutdown()


def gpu_is_idle(index: int, need_free_gib: float, samples: int = 5) -> tuple[bool, str]:
    states = []
    for _ in range(samples):
        states.append(gpu_state(index))
        time.sleep(2.0)
    busiest = max(state["util"] for state in states)
    free = min(state["free_gib"] for state in states)
    text = f"GPU {index} {states[0]['name']}: utilisation up to {busiest} %, {free:.1f} GiB free"
    return busiest <= 15 and free >= need_free_gib, text


# ----------------------------------------------------------------- test clip
def make_clip(path: Path, frames: int, width: int = 320, height: int = 180, fps: int = 30) -> None:
    """H.264 + AAC clip, BT.601 limited range and tagged so, with a flat colour patch and a moving bar."""
    import av
    import numpy as np
    from av.video.reformatter import VideoReformatter

    reformatter = VideoReformatter()
    with av.open(str(path), "w") as container:
        video = container.add_stream("libx264", rate=fps)
        video.width, video.height, video.pix_fmt = width, height, "yuv420p"
        video.options = {"crf": "12", "preset": "veryfast"}
        context = video.codec_context
        context.colorspace, context.color_primaries, context.color_trc, context.color_range = 6, 6, 6, 1
        audio = container.add_stream("aac", rate=48000)
        audio.layout = "stereo"
        yy, xx = np.mgrid[0:height, 0:width]
        for index in range(frames):
            rgb = np.empty((height, width, 3), np.uint8)
            rgb[..., 0] = (xx * 255 // width).astype(np.uint8)
            rgb[..., 1] = (yy * 255 // height).astype(np.uint8)
            rgb[..., 2] = 128
            bar = (index * 4) % (width - 16)
            rgb[height // 2 :, bar : bar + 16] = (240, 240, 240)
            rgb[8:72, 8:104] = COLOUR
            frame = reformatter.reformat(av.VideoFrame.from_ndarray(rgb, format="rgb24"), format="yuv420p", dst_colorspace="ITU601", dst_color_range="MPEG")
            frame.pts = index
            frame.time_base = Fraction(1, fps)
            for packet in video.encode(frame):
                container.mux(packet)
        for packet in video.encode():
            container.mux(packet)
        samples = int(48000 * frames / fps)
        position = 0
        while position < samples:
            count = min(1024, samples - position)
            t = (np.arange(count) + position) / 48000
            tone = (0.25 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
            chunk = av.AudioFrame.from_ndarray(np.stack([tone, tone]), format="fltp", layout="stereo")
            chunk.sample_rate = 48000
            chunk.pts = position
            chunk.time_base = Fraction(1, 48000)
            for packet in audio.encode(chunk):
                container.mux(packet)
            position += count
        for packet in audio.encode():
            container.mux(packet)


def inspect(path: Path) -> dict:
    """What a player sees: codec, tag, colour tags, frame count, audio, and the colour of the flat patch."""
    import av
    from av.video.reformatter import VideoReformatter

    info: dict = {}
    with av.open(str(path)) as container:
        video = container.streams.video[0]
        context = video.codec_context
        info.update(
            codec=context.name, tag=context.codec_tag, size=[video.width, video.height], colorspace=int(context.colorspace),
            primaries=int(context.color_primaries), trc=int(context.color_trc), range=int(context.color_range),
            video_start=float(video.start_time * video.time_base) if video.start_time is not None else None,
            audio=[stream.codec_context.name for stream in container.streams.audio],
        )
        if container.streams.audio:
            stream = container.streams.audio[0]
            info["audio_start"] = float(stream.start_time * stream.time_base) if stream.start_time is not None else None
        reformatter = VideoReformatter()
        count, patch = 0, None
        for frame in container.decode(video):
            count += 1
            if count == 5:
                matrix = "ITU709" if int(context.colorspace) == 1 else "ITU601"
                rgb = reformatter.reformat(frame, format="rgb24", src_colorspace=matrix, dst_color_range="JPEG").to_ndarray()
                sx, sy = rgb.shape[1] / 320, rgb.shape[0] / 180
                region = rgb[int(24 * sy) : int(56 * sy), int(24 * sx) : int(88 * sx)]
                patch = [round(float(value), 1) for value in region.reshape(-1, 3).mean(axis=0)]
        info.update(frames=count, patch=patch)
        packets, seconds = 0, 0.0
        if container.streams.audio:
            container.seek(0)
            for packet in container.demux(container.streams.audio[0]):
                if packet.size:
                    packets += 1
                    seconds += float((packet.duration or 0) * packet.time_base)
        info.update(audio_packets=packets, audio_seconds=round(seconds, 3))
    return info


# ----------------------------------------------------------------- engine process
class Engine:
    def __init__(self, command: list[str], env: dict):
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, text=True, encoding="utf-8", errors="replace", bufsize=1)
        self.events: queue.Queue = queue.Queue()
        self.history: list[dict] = []
        self.stderr: list[str] = []
        self.next_id = 0
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=lambda: self.stderr.extend(self.process.stderr), daemon=True).start()

    def _read(self) -> None:
        for line in self.process.stdout:
            line = line.strip()
            if line.startswith("{"):
                try:
                    self.events.put(json.loads(line))
                except json.JSONDecodeError:
                    pass
        self.events.put({"type": "eof"})

    def send(self, cmd: str, **fields) -> int:
        self.next_id += 1
        self.process.stdin.write(json.dumps({"cmd": cmd, "id": self.next_id, **fields}) + "\n")
        self.process.stdin.flush()
        return self.next_id

    def wait(self, predicate, timeout: float, what: str) -> dict:
        deadline = time.time() + timeout
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                raise TimeoutError(f"timed out after {timeout:.0f} s waiting for {what}")
            try:
                event = self.events.get(timeout=min(remaining, 1.0))
            except queue.Empty:
                continue
            self.history.append(event)
            if event.get("type") == "log" and event.get("level") in ("warning", "error"):
                print(f"        [{event['level']}] {str(event.get('message'))[:300]}", flush=True)
            if event.get("type") == "error":
                print(f"        [engine error] {str(event.get('message'))[:500]}", flush=True)
            if predicate(event):
                return event
            if event.get("type") == "eof":
                raise RuntimeError(f"engine process ended while waiting for {what}: {''.join(self.stderr)[-2000:]}")


def job(args, source: Path, output: Path, **overrides) -> dict:
    config = {
        "input": str(source), "output": str(output), "scale": args.scale, "models_dir": str(args.models_dir),
        "wan_weights": "auto", "block_offload": "auto", "tiling": "auto", "quality_preference": "auto", "attention_backend": "auto",
        "window_size": 16, "kv_window": None, "seed": 42, "detail": 1.0, "codec": "hevc_nvenc", "crf": 18, "preset": "fast",
        "copy_audio": True, "overwrite": True, "start_frame": 0, "max_frames": None, "use_external_ffmpeg": False, "ffmpeg_path": None,
        "preview_every": 24, "preview_dir": str(args.work / "previews"), "scratch_dir": str(args.work / "scratch"), "output_format": "video",
    }
    config.update(overrides)
    return config


def leftovers(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir() if p.name.startswith("."))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", type=Path, required=True, help="checkout of relayvsr-studio to test")
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True, help="folder for everything this test writes")
    parser.add_argument("--scale", type=int, default=4, choices=(2, 4))
    parser.add_argument("--gpu", type=int, default=0, help="NVML index of the card to test")
    parser.add_argument("--need-free-gib", type=float, default=9.0)
    parser.add_argument("--worker", nargs="+", help=argparse.SUPPRESS)  # stand-in engine for testing this script
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    for name in ("out", "scratch", "home"):
        (args.work / name).mkdir(exist_ok=True)
    out = args.work / "out"
    dry = bool(args.worker)

    sys.path.insert(0, str(args.source))
    os.environ["RELAYVSR_HOME"] = str(args.work / "home")
    from relayvsr_studio import __version__
    from relayvsr_studio.paths import GPU_ENV, scratch_environment

    print(f"RelayVSR Studio {__version__} from {args.source}")
    if not dry:
        idle, text = gpu_is_idle(args.gpu, args.need_free_gib)
        print(text)
        if not idle:
            print("BUSY: the GPU is in use; not starting the test.")
            return 3
        card = gpu_state(args.gpu)
    else:
        card = {"uuid": "GPU-2222", "name": "stand-in", "count": 2, "used_gib": 0.0}

    clip, long_clip = args.work / "clip.mp4", args.work / "long.mp4"
    make_clip(clip, 48)
    make_clip(long_clip, 900)
    print(f"test clips: {clip.name} (48 frames), {long_clip.name} (900 frames), 320x180, H.264 + AAC")

    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(args.source))
    env.update(scratch_environment(args.work / "scratch"))
    env[GPU_ENV] = card["uuid"]
    command = args.worker or [sys.executable, "-X", "utf8", "-m", "relayvsr_studio.engine.worker"]
    engine = Engine(command, env)
    started = time.time()
    try:
        # ------------------------------------------------------------- probe
        print("\n[1] probe (engine restricted to the card by UUID)")
        engine.send("probe", models_dir=str(args.models_dir))
        probe = engine.wait(lambda e: e.get("type") == "probe", 600, "the probe reply")  # a fresh Triton cache compiles here
        gpu = probe.get("gpu") or {}
        check(bool(gpu.get("available")), f"CUDA device available: {gpu.get('name')} ({gpu.get('total_gib')} GiB, driver {gpu.get('driver')}, triton={gpu.get('triton')})")
        check(probe.get("selected") == card["uuid"], f"selection reached the engine: {probe.get('selected')}")
        if not dry:
            check(str(gpu.get("uuid", "")).lower() == card["uuid"].lower(), f"engine runs on the selected card: {gpu.get('uuid')}")
            check(gpu.get("physical_index") == args.gpu, f"NVML index matched: {gpu.get('physical_index')}")
            check(len(probe.get("gpus") or []) == card["count"], f"all cards listed: {[(g['index'], g['name']) for g in probe.get('gpus') or []]}")
            check("hevc_nvenc" in (probe.get("encoders") or {}).get("pyav", []), "built-in hevc_nvenc encoder available")
        if not gpu.get("available"):
            return 1

        # ------------------------------------------------------------- complete job
        print("\n[2] complete job: hevc_nvenc, audio copy")
        target = out / "clip_x.mp4"
        began = time.time()
        cid = engine.send("upscale", job=job(args, clip, target))
        seen: dict = {}

        def collect(event):
            if event.get("id") == cid:
                seen.setdefault(event.get("type"), event)
            return event.get("type") == "finished" and event.get("id") == cid

        finished = engine.wait(collect, 1800, "the first job")
        result = finished.get("result") or {}
        check(bool(finished.get("ok")), f"job finished: {finished.get('error') or 'ok'} in {time.time() - began:.0f} s")
        if finished.get("ok"):
            plan = (seen.get("plan") or {}).get("plan", {})
            notes.append(f"plan: {plan.get('wan_weights')}, offload={plan.get('block_offload')}, tiles={plan.get('tiles')}, estimate {plan.get('estimate_gib')} / free {plan.get('free_gib')} GiB")
            notes.append(f"models: {(seen.get('models') or {}).get('details')} in {(seen.get('models') or {}).get('load_seconds')} s")
            notes.append(f"speed: {result.get('fps')} fps, peak VRAM {result.get('peak_vram_gib')} GiB, timings {result.get('timings_ms')}")
            check(result.get("frames") == 48 or dry, f"all 48 frames processed: {result.get('frames')}")
            check(result.get("audio_mode") == "copy" or dry, f"audio copied: {result.get('audio_mode')}")
            check("files" in seen and len(seen["files"].get("temporary", [])) == 2, "temporary files were announced to the host")
            check(bool(result.get("timings_ms")) or dry, f"stage timings resolved: {sorted(result.get('timings_ms') or {})}")
            check(target.is_file(), f"output exists: {target.name} ({target.stat().st_size / 1e6:.2f} MB)" if target.is_file() else "output exists")
            check(leftovers(out) == [], f"no temporary files left: {leftovers(out)}")
            if not dry and target.is_file():
                info = inspect(target)
                notes.append(f"output: {info}")
                check(info["codec"] == "hevc" and info["tag"] == "hvc1", f"HEVC tagged hvc1: {info['codec']} / {info['tag']}")
                check(info["size"] == [320 * args.scale, 180 * args.scale], f"size {info['size']}")
                hd = info["size"][0] >= 1280 or info["size"][1] > 576
                check(info["colorspace"] == (1 if hd else 6) and info["range"] == 1, f"colour tags: matrix {info['colorspace']}, primaries {info['primaries']}, transfer {info['trc']}, range {info['range']}")
                check(info["frames"] == 48, f"decodes to 48 frames: {info['frames']}")
                check(info["audio"] == ["aac"] and info["audio_packets"] > 0, f"audio stream: {info['audio']}, {info['audio_packets']} packets, {info.get('audio_seconds')} s")
                check(abs((info.get("audio_start") or 0.0) - (info.get("video_start") or 0.0)) < 0.05, f"audio and video start together: {info.get('audio_start')} / {info.get('video_start')}")
                error = max(abs(a - b) for a, b in zip(info["patch"], COLOUR, strict=True))
                check(error <= 10, f"flat colour {COLOUR} comes out as {info['patch']} (largest error {error:.1f} levels)")

        # ------------------------------------------------------------- pause, resume, cancel
        print("\n[3] pause (VRAM released), resume, cancel")
        target2 = out / "long_x.mp4"
        cid = engine.send("upscale", job=job(args, long_clip, target2))
        engine.wait(lambda e: e.get("type") == "progress" and e.get("id") == cid and e.get("frame", 0) >= 12, 600, "progress of the second job")
        before = card["used_gib"] if dry else gpu_state(args.gpu)["used_gib"]
        engine.send("pause")
        paused = engine.wait(lambda e: (e.get("type") == "stage" and e.get("stage") == "paused") or e.get("type") == "finished", 120, "the pause") if not dry else {"stage": "paused"}
        check(paused.get("stage") == "paused", f"paused; engine reports {paused.get('released_gib')} GiB released")
        if not dry:
            time.sleep(2.0)
            during = gpu_state(args.gpu)["used_gib"]
            check(before - during > 1.0, f"VRAM in use on the card: {before:.1f} GiB -> {during:.1f} GiB while paused")
        else:
            time.sleep(0.3)
        frame_at_pause = max((e.get("frame", 0) for e in engine.history if e.get("type") == "progress" and e.get("id") == cid), default=0)
        engine.send("resume")
        if not dry:
            engine.wait(lambda e: e.get("type") == "stage" and e.get("stage") == "resumed", 180, "the resume")
        engine.wait(lambda e: e.get("type") == "progress" and e.get("id") == cid and e.get("frame", 0) > frame_at_pause + 5, 300, "progress after resume")
        check(True, f"resumed and continued past frame {frame_at_pause}")
        sent = time.time()
        engine.send("cancel")
        cancelled = engine.wait(lambda e: e.get("type") == "finished" and e.get("id") == cid, 120, "the cancelled job")
        check(bool(cancelled.get("cancelled")), f"cancelled {time.time() - sent:.1f} s after the request")
        time.sleep(0.5)
        check(not target2.exists() and leftovers(out) == [], f"nothing left of the cancelled job: {leftovers(out)} {'(output exists)' if target2.exists() else ''}")

        # ------------------------------------------------------------- job after a cancel, trimmed start, software encoder
        print("\n[4] next job after the cancel: starts at frame 12, libx264, .mkv")
        target3 = out / "clip_trim.mkv"
        cid = engine.send("upscale", job=job(args, clip, target3, start_frame=12, codec="libx264", crf=20))
        seen3: dict = {}

        def collect3(event):
            if event.get("id") == cid:
                seen3.setdefault(event.get("type"), event)
            return event.get("type") == "finished" and event.get("id") == cid

        finished = engine.wait(collect3, 900, "the third job")
        result = finished.get("result") or {}
        check(bool(finished.get("ok")), f"job finished: {finished.get('error') or 'ok'}")
        if finished.get("ok"):
            check(result.get("frames") == 36 or dry, f"36 frames from frame 12 on: {result.get('frames')}")
            check(result.get("audio_mode") == "copy" or dry, f"audio kept for a trimmed start: {result.get('audio_mode')}")
            if not dry and target3.is_file():
                info = inspect(target3)
                notes.append(f"trimmed output: {info}")
                check(info["frames"] == 36 and info["audio"] == ["aac"], f"{info['frames']} frames, audio {info['audio']}")
                if info.get("audio_seconds"):
                    check(abs(info["audio_seconds"] - 1.2) < 0.15, f"audio covers the remaining 1.2 s: {info['audio_seconds']:.2f} s")

        # ------------------------------------------------------------- shutdown
        print("\n[5] shutdown")
        engine.send("shutdown")
        engine.wait(lambda e: e.get("type") in ("bye", "eof"), 30, "the goodbye")
        try:
            code = engine.process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            code = None
        check(code == 0, f"engine process exited with code {code}")
        if not dry:
            time.sleep(2.0)
            after = gpu_state(args.gpu)["used_gib"]
            check(after <= card["used_gib"] + 0.5, f"VRAM returned: {card['used_gib']:.1f} GiB before the test, {after:.1f} GiB after")
    except (TimeoutError, RuntimeError) as error:
        check(False, str(error))
    finally:
        if engine.process.poll() is None:
            engine.process.kill()
    print(f"\ntotal {time.time() - started:.0f} s")
    for note in notes:
        print("note:", note)
    errors = [e for e in engine.history if e.get("type") == "error" or (e.get("type") == "log" and e.get("level") == "error")]
    for event in errors[:5]:
        print("engine error:", str(event.get("message"))[:400])
    print("\nRESULT:", "PASSED" if not failures else f"FAILED ({len(failures)}): " + "; ".join(failures))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
