"""Portable desktop launcher: runs the app via the bundled python_env's own
python.exe (a full, working venv copied alongside), instead of freezing
numpy/torch/etc. into this exe. Avoids every PyInstaller-bundling bug hit
with the all-in-one frozen build (missing data files, DLL collisions).

Expected layout next to this exe:
    UEH-DS-Portable.exe   (this launcher, compiled)
    python_env/           (a full copy of a working venv)
    app.py, core/, models/, pages/, sample_data/, footer.html, .streamlit/
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import webbrowser

PORT = "8501"


def _base_dir() -> str:
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def _open_browser() -> None:
    time.sleep(4.0)
    webbrowser.open(f"http://localhost:{PORT}")


def main() -> None:
    base = _base_dir()
    python_exe = os.path.join(base, "python_env", "Scripts", "python.exe")
    app_path = os.path.join(base, "app.py")

    if not os.path.isfile(python_exe):
        print(f"ERROR: bundled Python not found at {python_exe}")
        print("Make sure the python_env folder sits next to this exe.")
        input("Press Enter to exit...")
        sys.exit(1)

    env = os.environ.copy()
    env["STREAMLIT_GLOBAL_DEVELOPMENT_MODE"] = "false"
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    env["STREAMLIT_SERVER_FILE_WATCHER_TYPE"] = "none"

    threading.Thread(target=_open_browser, daemon=True).start()

    subprocess.run(
        [
            python_exe,
            "-m",
            "streamlit",
            "run",
            app_path,
            "--server.headless=true",
            f"--server.port={PORT}",
            "--browser.gatherUsageStats=false",
            "--server.fileWatcherType=none",
            "--global.developmentMode=false",
        ],
        cwd=base,
        env=env,
    )


if __name__ == "__main__":
    main()
