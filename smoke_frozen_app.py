import os
import subprocess
import sys
import time
from pathlib import Path


if sys.platform == "win32":
    executable = Path("dist/Fitbench/Fitbench.exe")
elif sys.platform == "darwin":
    executable = Path("dist/Fitbench.app/Contents/MacOS/Fitbench")
else:
    raise SystemExit(f"Unsupported smoke-test platform: {sys.platform}")

if not executable.is_file():
    raise SystemExit(f"Packaged executable not found: {executable}")

env = os.environ.copy()
env["QT_QPA_PLATFORM"] = "offscreen"
process = subprocess.Popen(
    [str(executable.resolve())],
    env=env,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
)

try:
    deadline = time.monotonic() + 15
    while process.poll() is None and time.monotonic() < deadline:
        time.sleep(0.25)
    if process.poll() is not None:
        output, _ = process.communicate()
        raise SystemExit(f"Fitbench exited during startup ({process.returncode}):\n{output}")
    print(f"Packaged app started successfully: {executable}")
finally:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
