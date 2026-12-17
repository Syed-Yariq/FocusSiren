"""Build standalone FocusSiren.exe with bundled MediaPipe model via PyInstaller."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parent
    face_model_path = root / "assets" / "face_landmarker.task"
    hand_model_path = root / "assets" / "hand_landmarker.task"
    for model_path in (face_model_path, hand_model_path):
        if not model_path.is_file():
            print(f"ERROR: Missing MediaPipe model at {model_path}")
            return 1

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--windowed",
        "--name",
        "FocusSiren",
        "--add-data",
        f"{face_model_path};assets",
        "--add-data",
        f"{hand_model_path};assets",
        "--collect-binaries",
        "mediapipe",
        "--collect-data",
        "mediapipe",
        "--hidden-import",
        "pyttsx3.drivers",
        "--hidden-import",
        "pyttsx3.drivers.sapi5",
        "--exclude-module",
        "torch",
        "--exclude-module",
        "tensorflow",
        "--exclude-module",
        "transformers",
        "--exclude-module",
        "ultralytics",
        "--exclude-module",
        "tkinter",
        "--exclude-module",
        "pytest",
        str(root / "main.py"),
    ]

    print("Running PyInstaller:", " ".join(cmd))
    return subprocess.call(cmd, cwd=str(root))


if __name__ == "__main__":
    raise SystemExit(main())
