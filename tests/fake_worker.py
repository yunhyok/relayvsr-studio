"""Stand-in for the engine worker in GUI tests. Speaks the same JSON-lines protocol.

How a job behaves is chosen by the name of its input file:
  ``stuck``  ignores cancel (the GUI has to kill the process)
  ``crash``  the process dies at its third frame
  ``fail``   ends with an error
  ``long``   600 frames instead of FAKE_FRAMES
Environment: FAKE_FRAMES (default 20), FAKE_DT seconds per frame (0.02), FAKE_GPUS (JSON list for probe),
FAKE_BROKEN_GPU (UUID of a card on which CUDA does not start).
Every job announces a temporary file next to its output, creates it, and removes it unless it crashes.
"""

import json
import os
import sys
import threading
import time
from pathlib import Path

lock = threading.Lock()


def emit(obj):
    with lock:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()


jobs = []  # [cancel event, pause event, thread]
emit({"type": "hello", "pid": os.getpid(), "python": "fake"})


def upscale(command, cancel, pause):
    cid, job = command["id"], command["job"]
    name = Path(job["input"]).name
    frames = 600 if ("long" in name or "stuck" in name) else int(os.environ.get("FAKE_FRAMES", "20"))
    dt = float(os.environ.get("FAKE_DT", "0.02"))
    output = Path(job["output"])
    temporary = output.with_name(f".relayvsr-fake-{output.stem}.mp4")
    temporary.write_bytes(b"partial encode")
    emit({"type": "files", "temporary": [str(temporary), str(output.with_name(f".{output.stem}.muxing.mp4"))], "id": cid})
    emit({"type": "stage", "stage": "run", "total": frames, "input_size": [64, 48], "output_size": [256, 192], "id": cid})
    if "fail" in name:
        temporary.unlink()
        emit({"type": "finished", "id": cid, "ok": False, "error": "ValueError: Input has no video stream.", "traceback": "..."})
        return
    for index in range(1, frames + 1):
        while pause.is_set() and not cancel.is_set():
            time.sleep(0.01)
        if cancel.is_set() and "stuck" not in name:
            temporary.unlink()
            emit({"type": "finished", "id": cid, "ok": False, "cancelled": True})
            return
        if "crash" in name and index == 3:
            os._exit(3)
        time.sleep(dt)
        emit({"type": "progress", "frame": index, "total": frames, "fps": 12.5, "eta": 3700.0, "vram_gib": 1.0, "vram_peak_gib": 2.0, "keyframes": 1, "id": cid})
    temporary.unlink()
    output.write_bytes(b"video")
    emit({"type": "finished", "id": cid, "ok": True, "result": {"output": str(output), "frames": frames, "fps": 12.5, "peak_vram_gib": 2.0, "output_size": [256, 192], "audio_mode": "aac"}})


for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    command = json.loads(line)
    cmd = command.get("cmd")
    if cmd == "probe":
        gpus = json.loads(os.environ.get("FAKE_GPUS", "[]"))
        selected = os.environ.get("RELAYVSR_GPU", "")
        active = next((gpu for gpu in gpus if gpu["uuid"] == selected), gpus[0] if gpus else {"name": "Fake GPU", "index": 0})
        if selected and selected == os.environ.get("FAKE_BROKEN_GPU"):
            emit({"type": "probe", "id": command.get("id"), "gpus": gpus, "selected": selected, "gpu": {"available": False}, "error": "No CUDA GPU detected.", "encoders": {"pyav": [], "ffmpeg": []}})
            continue
        emit({
            "type": "probe", "id": command.get("id"), "gpus": gpus, "selected": selected,
            "gpu": {"available": True, "name": active["name"], "physical_index": active.get("index"), "total_gib": 16, "architecture": "fake", "triton": True, "capability": [12, 0]},
            "encoders": {"pyav": ["libx264"], "ffmpeg": []},
        })
    elif cmd == "upscale":
        cancel, pause = threading.Event(), threading.Event()
        thread = threading.Thread(target=upscale, args=(command, cancel, pause), daemon=True)
        jobs.append((cancel, pause, thread))
        thread.start()
    elif cmd in ("pause", "resume"):
        for _, pause, thread in jobs:
            if thread.is_alive():
                pause.set() if cmd == "pause" else pause.clear()
        emit({"type": "paused" if cmd == "pause" else "resumed", "id": command.get("id")})
    elif cmd == "cancel":
        for cancel, _, thread in jobs:
            if thread.is_alive():
                cancel.set()
        emit({"type": "cancelling", "id": command.get("id")})
    elif cmd == "shutdown":
        for cancel, _, thread in jobs:
            cancel.set()
        for _, _, thread in jobs:
            thread.join(1.0)
        emit({"type": "bye"})
        os._exit(0)
