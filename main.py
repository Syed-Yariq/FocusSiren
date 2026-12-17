"""FocusSiren application entry point with clean shutdown hooks."""

from __future__ import annotations

import atexit
import os
import signal
import sys

from PyQt6.QtWidgets import QApplication

from src.ui import MainWindow


def main() -> int:
    # Ensure headless/offscreen runs don't fail on Windows font/scaling quirks
    app = QApplication(sys.argv)
    app.setApplicationName("FocusSiren")

    window = MainWindow(auto_bootstrap_ollama=True, enable_audio=True)

    # Guarantee webcam release, alarm stop, and Ollama VRAM unload on any exit path
    app.aboutToQuit.connect(window.shutdown)
    atexit.register(window.shutdown)

    def _sigint_handler(_sig, _frame) -> None:
        window.shutdown()
        app.quit()

    try:
        signal.signal(signal.SIGINT, _sigint_handler)
    except (ValueError, OSError):
        pass

    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
