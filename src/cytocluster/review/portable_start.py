"""CytoCluster review launcher. Run with:  python3 start.py   (Windows: py -3 start.py)

First run: creates a private Python environment in this folder (.venv) and installs the app (~5 min, needs
internet). Later runs start in seconds. Your work is saved in review.sqlite in this folder.
Nothing leaves this computer: the app only listens on 127.0.0.1.
"""

import glob
import os
import socket
import subprocess
import sys
import threading
import time
import venv
import webbrowser

HERE = os.path.dirname(os.path.abspath(__file__))
VENV = os.path.join(HERE, ".venv")
PY = os.path.join(VENV, "Scripts", "python.exe") if os.name == "nt" else os.path.join(VENV, "bin", "python")
STAMP = os.path.join(VENV, ".installed")


def fail(msg):
    print("\nERROR: " + msg)
    sys.exit(1)


def free_port(start=8765):
    for port in range(start, start + 50):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    fail("no free port between 8765 and 8815")


def install():
    wheels = sorted(glob.glob(os.path.join(HERE, "cytocluster-*.whl")))
    if not wheels:
        fail("cytocluster-*.whl is missing from this folder; ask for a complete package.")
    if not os.path.exists(PY):
        print("Creating the Python environment (one time)...", flush=True)
        venv.create(VENV, with_pip=True)
    print("Installing the review app (one time, a few minutes)...", flush=True)
    pip = [PY, "-m", "pip", "install", "--disable-pip-version-check", "-q"]
    if subprocess.call(pip + ["--upgrade", "pip"]) or subprocess.call(pip + [wheels[-1] + "[review]"]):
        fail("installation failed (check the internet connection, then run start.py again).")
    open(STAMP, "w").write(os.path.basename(wheels[-1]))


def main():
    if sys.version_info < (3, 10):  # noqa: UP036  (runs on the reviewer's Python, not ours)
        fail(f"Python 3.10 or newer is needed (this is {sys.version.split()[0]}). "
             "Install Python 3.12 from https://www.python.org/downloads/ and run start.py again.")
    whl = sorted(glob.glob(os.path.join(HERE, "cytocluster-*.whl")))
    if not os.path.exists(STAMP) or (whl and open(STAMP).read().strip() != os.path.basename(whl[-1])):
        install()
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    print("Loading the data (about 30 seconds)...", flush=True)
    threading.Thread(target=lambda: (time.sleep(20), webbrowser.open(url)), daemon=True).start()
    code = ("import sys; from cytocluster.review.pack import serve_package; "
            "serve_package(sys.argv[1], port=int(sys.argv[2]))")
    try:
        sys.exit(subprocess.call([PY, "-c", code, HERE, str(port)]))
    except KeyboardInterrupt:
        print("\nStopped. Your work is saved in review.sqlite.")


if __name__ == "__main__":
    main()
