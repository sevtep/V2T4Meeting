"""
Lightweight launcher for Voice2Text4Meeting.
This gets packaged into a small exe (~5 MB) that finds the conda
environment and starts gui.py — no PyTorch bundled.
"""

import os
import subprocess
import sys
from pathlib import Path


def find_conda_python() -> str | None:
    """Find the whisperx conda env's python executable."""
    candidates = []

    # 1. Check common Anaconda / Miniconda locations
    for base in [
        Path(os.environ.get("USERPROFILE", "")) / "anaconda3",
        Path(os.environ.get("USERPROFILE", "")) / "miniconda3",
        Path(os.environ.get("LOCALAPPDATA", "")) / "anaconda3",
        Path(os.environ.get("LOCALAPPDATA", "")) / "miniconda3",
        Path("C:/ProgramData/anaconda3"),
        Path("C:/ProgramData/miniconda3"),
    ]:
        p = base / "envs" / "whisperx" / "python.exe"
        if p.is_file():
            candidates.append(str(p))

    # 2. Try `conda info --envs` as fallback
    if not candidates:
        try:
            out = subprocess.check_output(
                ["conda", "info", "--envs"], text=True, stderr=subprocess.DEVNULL
            )
            for line in out.splitlines():
                if "whisperx" in line:
                    env_path = line.split()[-1]
                    p = Path(env_path) / "python.exe"
                    if p.is_file():
                        candidates.append(str(p))
        except Exception:
            pass

    return candidates[0] if candidates else None


def main():
    # gui.py lives next to the exe (or next to this .py during dev)
    if getattr(sys, "frozen", False):
        app_dir = Path(sys.executable).parent
    else:
        app_dir = Path(__file__).parent

    gui_path = app_dir / "gui.py"
    if not gui_path.is_file():
        _error(f"gui.py not found in:\n{app_dir}")
        return

    python = find_conda_python()
    if not python:
        _error(
            "Could not find the 'whisperx' conda environment.\n\n"
            "Please run install.bat first to set up the environment."
        )
        return

    # Launch gui.py with the conda python (no console window)
    subprocess.Popen(
        [python, str(gui_path)],
        cwd=str(app_dir),
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
    )


def _error(msg: str):
    """Show error as a simple tkinter messagebox (always available)."""
    try:
        import tkinter as tk
        from tkinter import messagebox
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Voice2Text4Meeting", msg)
        root.destroy()
    except Exception:
        print(f"ERROR: {msg}", file=sys.stderr)


if __name__ == "__main__":
    main()
