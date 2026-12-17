"""Smoke tests for synthetic siren generation, escalating volume, and headless PyQt6 UI."""

from __future__ import annotations

import os
import sys
import wave
from pathlib import Path

from src.alarm import AlarmEngine, generate_default_siren


def test_synthetic_siren_wav_generates_cleanly(tmp_path: Path) -> None:
    wav_path = tmp_path / "test_siren.wav"
    out = generate_default_siren(wav_path, duration_s=2.0, sample_rate=44100)

    assert out == wav_path
    assert wav_path.is_file()
    assert wav_path.stat().st_size > 100_000

    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 44100
        assert wf.getnframes() == 88200


def test_alarm_escalating_volume_ramps_50_to_100_percent(tmp_path: Path) -> None:
    engine = AlarmEngine(
        default_siren_path=tmp_path / "siren.wav",
        volume=1.0,
        escalating_volume=True,
        enable_audio=False,
    )
    assert engine.compute_effective_volume(0.0) == 0.5
    assert 0.70 < engine.compute_effective_volume(7.5) < 0.80
    assert engine.compute_effective_volume(15.0) == 1.0
    assert engine.compute_effective_volume(30.0) == 1.0
    engine.shutdown()


def test_pyqt6_main_window_initializes_cleanly_headless() -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PyQt6.QtWidgets import QApplication

    from src.ui import MainWindow

    app = QApplication.instance() or QApplication([])
    win = MainWindow(auto_bootstrap_ollama=False, enable_audio=False)
    try:
        assert win.windowTitle() == "FocusSiren"
        assert win.timer_label.text() == "25:00"
        assert win.status_pill.text() == "IDLE"
        assert win.preview_card.isVisible() is False
        assert win.settings_card.isVisible() is False

        # Ensure none of the prohibited heavy ML frameworks are imported
        for forbidden in ("torch", "tensorflow", "transformers", "ultralytics"):
            assert forbidden not in sys.modules
    finally:
        win.shutdown()
        win.close()
        app.processEvents()
