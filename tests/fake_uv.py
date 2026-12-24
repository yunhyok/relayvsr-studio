#!/usr/bin/env python3
"""Stand-in for uv in tests: records every call and imitates the few commands the app uses."""

import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
state = Path(os.environ["FAKE_UV_STATE"])
calls = json.loads(state.read_text()) if state.exists() else []
calls.append(args)
state.write_text(json.dumps(calls))

if args[:1] == ["venv"]:
    env = Path(args[1])
    scripts, python_name = ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")
    (env / scripts).mkdir(parents=True, exist_ok=True)
    (env / ("Lib" if os.name == "nt" else "lib")).mkdir(exist_ok=True)
    (env / "pyvenv.cfg").write_text("home = fake\n")
    python = env / scripts / python_name
    if not python.exists():
        python.write_bytes(b"")  # only its existence matters to the tests
    print("Creating virtual environment")
elif args[:2] == ["pip", "freeze"]:
    print(os.environ.get("FAKE_UV_FREEZE", ""))
elif args[:2] == ["pip", "install"]:
    if os.environ.get("FAKE_UV_OFFLINE") and "--constraint" in args:
        print("error: Failed to fetch: `https://pypi.org/simple/av/`")
        sys.exit(2)
    print("Installed 1 package")
