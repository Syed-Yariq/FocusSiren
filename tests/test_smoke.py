"""Smoke tests for synthetic siren generation, escalating volume, and headless PyQt6 UI."""

from __future__ import annotations

import os
import sys
import wave
from pathlib import Path

from src.alarm import AlarmEngine, generate_default_siren
from src.gatekeeper import GatekeeperThread, classify_phone_hand_landmarks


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


def test_gatekeeper_calibrated_pitch_only_and_hand_phone_grip() -> None:
    # Vertical monitor baseline at -35 deg pitch, -30 deg yaw; Pitch-Only ignores yaw
    gk = GatekeeperThread(
        pitch_drop_threshold_deg=12.0,
        ignore_yaw=True,
        baseline_pitch_deg=-35.0,
        baseline_yaw_deg=-30.0,
    )
    # Normal focused angle (-35 raw => rel_pitch 0) and wide yaw turn (rel_yaw -45)
    susp, _ = gk._classify_posture(
        face_present=True, rel_pitch_deg=-2.0, rel_yaw_deg=-45.0, hand_phone_pose=False
    )
    assert susp is False

    # Looking further down (-14 deg relative drop below baseline) -> suspicious
    susp, reason = gk._classify_posture(
        face_present=True, rel_pitch_deg=-14.0, rel_yaw_deg=0.0, hand_phone_pose=False
    )
    assert susp is True
    assert "Looking down" in reason

    # Hand held in phone-grip posture even while looking straight at monitor -> suspicious
    susp, reason = gk._classify_posture(
        face_present=True, rel_pitch_deg=0.0, rel_yaw_deg=0.0, hand_phone_pose=True
    )
    assert susp is True
    assert "Hand" in reason

    # Synthetic curled hand landmarks in chest/phone zone
    wrist = (0.50, 0.78)
    lms = [wrist] * 21
    for mcp_i in (5, 9, 13, 17):
        lms[mcp_i] = (0.50, 0.62)
    for tip_i in (8, 12, 16, 20):
        lms[tip_i] = (0.52, 0.57)  # curled close to knuckles (ratio ~1.3)
    lms[4] = (0.48, 0.60)
    is_phone, boxes = classify_phone_hand_landmarks([lms])
    assert is_phone is True
    assert len(boxes) == 1
