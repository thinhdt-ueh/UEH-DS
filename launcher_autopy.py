"""UEH-DS launcher — no bundled Python, no hardcoded path.

On each run this:
  1. Auto-detects a Python 3 installation already on this machine (PATH,
     the `py` launcher, the Windows registry, common install folders).
     Nothing here is a fixed path baked in at build time.
  2. On first run only, creates a private virtual environment next to
     this exe (".venv_runtime") using that interpreter, and installs
     this app's dependencies into it — never touches the system Python.
  3. Runs the Streamlit app (app.py, sitting next to this exe) using
     that private venv, and opens the browser.

Expected layout next to this exe:
    UEH-DS-Launcher.exe
    app.py, core/, models/, pages/, sample_data/, footer.html,
    .streamlit/, requirements.txt
"""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser

PORT = "8501"
VENV_DIRNAME = ".venv_runtime"
MIN_PYTHON = (3, 10)


def _base_dir() -> str:
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def _version_ok(python_exe: str) -> bool:
    try:
        out = subprocess.run(
            [python_exe, "-c", "import sys; print(sys.version_info[:2])"],
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode != 0:
            return False
        major, minor = eval(out.stdout.strip())
        return (major, minor) >= MIN_PYTHON
    except Exception:
        return False


def _candidates_from_registry() -> list[str]:
    try:
        import winreg
    except ImportError:
        return []
    found: list[str] = []
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        for view in (0, winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
            try:
                base = winreg.OpenKey(hive, r"SOFTWARE\Python\PythonCore", 0, winreg.KEY_READ | view)
            except OSError:
                continue
            try:
                i = 0
                while True:
                    try:
                        ver = winreg.EnumKey(base, i)
                    except OSError:
                        break
                    i += 1
                    try:
                        with winreg.OpenKey(base, ver + r"\InstallPath") as ip:
                            try:
                                path, _ = winreg.QueryValueEx(ip, "ExecutablePath")
                                found.append(path)
                                continue
                            except OSError:
                                pass
                            path, _ = winreg.QueryValueEx(ip, "")
                            found.append(os.path.join(path, "python.exe"))
                    except OSError:
                        continue
            finally:
                winreg.CloseKey(base)
    return found


def _candidates_common_dirs() -> list[str]:
    patterns = [
        os.path.expandvars(r"%LocalAppData%\Programs\Python\Python3*\python.exe"),
        r"C:\Python3*\python.exe",
        r"C:\Program Files\Python3*\python.exe",
        r"C:\Program Files (x86)\Python3*\python.exe",
    ]
    found: list[str] = []
    for pattern in patterns:
        found.extend(glob.glob(pattern))
    return found


def find_system_python() -> str | None:
    """Look for a usable Python 3 on THIS machine — never a fixed path."""
    py_launcher = shutil.which("py")
    if py_launcher:
        try:
            out = subprocess.run(
                [py_launcher, "-3", "-c", "import sys; print(sys.executable)"],
                capture_output=True, text=True, timeout=10,
            )
            exe = out.stdout.strip()
            if out.returncode == 0 and exe and os.path.isfile(exe) and _version_ok(exe):
                return exe
        except Exception:
            pass

    for name in ("python", "python3"):
        exe = shutil.which(name)
        if exe and _version_ok(exe):
            return exe

    for exe in _candidates_from_registry() + _candidates_common_dirs():
        if os.path.isfile(exe) and _version_ok(exe):
            return exe

    return None


def _venv_python(base: str) -> str:
    return os.path.join(base, VENV_DIRNAME, "Scripts", "python.exe")


def _ensure_env(base: str, system_python: str) -> str:
    venv_python = _venv_python(base)
    marker = os.path.join(base, VENV_DIRNAME, ".install_complete")

    if os.path.isfile(venv_python) and os.path.isfile(marker):
        return venv_python

    print("First run: setting up a private environment for UEH-DS (only happens once)...")
    print(f"Using system Python: {system_python}")

    venv_dir = os.path.join(base, VENV_DIRNAME)
    if not os.path.isfile(venv_python):
        print("Creating virtual environment...")
        subprocess.run([system_python, "-m", "venv", venv_dir], check=True, cwd=base)

    print("Installing dependencies (this can take several minutes on first run)...")
    subprocess.run(
        [venv_python, "-m", "pip", "install", "--upgrade", "pip"],
        check=True, cwd=base,
    )
    subprocess.run(
        [venv_python, "-m", "pip", "install", "torch", "--index-url", "https://download.pytorch.org/whl/cpu"],
        check=True, cwd=base,
    )
    subprocess.run(
        [venv_python, "-m", "pip", "install", "-r", os.path.join(base, "requirements.txt")],
        check=True, cwd=base,
    )

    with open(marker, "w", encoding="utf-8") as f:
        f.write("ok")
    print("Setup complete.")
    return venv_python


def _open_browser() -> None:
    time.sleep(4.0)
    webbrowser.open(f"http://localhost:{PORT}")


def main() -> None:
    base = _base_dir()

    system_python = find_system_python()
    if not system_python:
        print("ERROR: No Python 3.10+ installation was found on this machine.")
        print("Install Python from https://www.python.org/downloads/ (check")
        print('"Add python.exe to PATH" during install), then run this again.')
        input("Press Enter to exit...")
        sys.exit(1)

    try:
        venv_python = _ensure_env(base, system_python)
    except subprocess.CalledProcessError as exc:
        print(f"ERROR: setup failed ({exc}). Check your internet connection and try again.")
        input("Press Enter to exit...")
        sys.exit(1)

    env = os.environ.copy()
    env["STREAMLIT_GLOBAL_DEVELOPMENT_MODE"] = "false"
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    env["STREAMLIT_SERVER_FILE_WATCHER_TYPE"] = "none"

    threading.Thread(target=_open_browser, daemon=True).start()

    subprocess.run(
        [
            venv_python,
            "-m",
            "streamlit",
            "run",
            os.path.join(base, "app.py"),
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
