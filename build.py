"""
Build Voice2Text4Meeting launcher exe.

Usage:
    python build.py

Produces: dist/Voice2Text4Meeting.exe (~5 MB)
Copy it to the project folder alongside gui.py.
"""

import subprocess
import sys

def main():
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm",
        "--onefile",
        "--windowed",
        "--name", "Voice2Text4Meeting",
        "launcher.py",
    ]
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    print("\nDone! Exe is at: dist/Voice2Text4Meeting.exe")
    print("Copy it to the project folder next to gui.py to use.")


if __name__ == "__main__":
    main()
