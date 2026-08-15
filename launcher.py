"""Desktop entry point: launches the Streamlit server and opens a browser tab.

Used only by the PyInstaller build (see build_exe.py) — running the app for
development still uses `streamlit run app.py` directly.
"""
from __future__ import annotations

import os
import sys
import threading
import time
import webbrowser

PORT = "8501"


def _base_dir() -> str:
    if getattr(sys, "frozen", False):
        return sys._MEIPASS  # type: ignore[attr-defined]
    return os.path.dirname(os.path.abspath(__file__))


def _open_browser() -> None:
    time.sleep(3.0)
    webbrowser.open(f"http://localhost:{PORT}")


def main() -> None:
    app_path = os.path.join(_base_dir(), "app.py")

    os.environ.setdefault("STREAMLIT_SERVER_HEADLESS", "true")
    os.environ.setdefault("STREAMLIT_SERVER_PORT", PORT)
    os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
    os.environ.setdefault("STREAMLIT_SERVER_FILE_WATCHER_TYPE", "none")
    os.environ.setdefault("STREAMLIT_GLOBAL_DEVELOPMENT_MODE", "false")

    threading.Thread(target=_open_browser, daemon=True).start()

    from streamlit.web import cli as stcli

    sys.argv = [
        "streamlit",
        "run",
        app_path,
        "--server.headless=true",
        f"--server.port={PORT}",
        "--browser.gatherUsageStats=false",
        "--server.fileWatcherType=none",
        "--global.developmentMode=false",
    ]
    sys.exit(stcli.main())


if __name__ == "__main__":
    main()
