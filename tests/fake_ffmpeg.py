#!/usr/bin/env python3
"""Stand-in for the ffmpeg executable in tests.

It floods stderr before reading its input, like an encoder that warns on every frame, and then
either copies stdin to the output file (FAKE_FFMPEG=ok) or dies with a message (FAKE_FFMPEG=die).
The command line it was started with is written next to the output as ``<output>.args``.
"""

import os
import sys

sys.stderr.write("[fake] warning: something about every frame\n" * 12000)  # ~0.5 MB, more than any pipe holds
sys.stderr.flush()
if os.environ.get("FAKE_FFMPEG") == "die":
    sys.stderr.write("[h264_nvenc @ 0x1] No capable devices found\n")
    sys.stderr.flush()
    sys.exit(187)
output = sys.argv[-1]
with open(output + ".args", "w", encoding="utf-8") as handle:
    handle.write("\n".join(sys.argv[1:]))
data = sys.stdin.buffer.read()
with open(output, "wb") as handle:
    handle.write(len(data).to_bytes(8, "little"))
sys.exit(0)
