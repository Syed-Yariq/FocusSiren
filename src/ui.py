"""Minimalist dark-mode PyQt6 main window for FocusSiren."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import psutil
from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QCloseEvent, QFont, QImage, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from src.alarm import AlarmEngine
from src.gatekeeper import (
    DEFAULT_FPS,
    DEFAULT_PITCH_DROP_THRESHOLD_DEG,
    GatekeeperThread,
    PoseStatus,
)
from src.ollama_bootstrap import OllamaBootstrapper
from src.ollama_judge import (
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_URL,
    JudgeResult,
    OllamaHealth,
    OllamaJudge,
)
from src.state_machine import (
    AlertState,
    FocusStateMachine,
    PomodoroPhase,
    StateAction,
    TimerConfig,
)


DARK_STYLESHEET = """
QMainWindow, QWidget#root {
    background-color: #121316;
    color: #ECEEF2;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
}

QFrame#card {
    background-color: #1A1C21;
    border: 1px solid #282B33;
    border-radius: 12px;
}

QFrame#statTile {
    background-color: #16181D;
    border: 1px solid #242730;
    border-radius: 10px;
}

QFrame#footer {
    background-color: #16181D;
    border-top: 1px solid #252830;
}

QLabel#appTitle {
    font-size: 16px;
    font-weight: 700;
    color: #F3F5F8;
    letter-spacing: 0.4px;
}

QLabel#phaseLabel {
    font-size: 12px;
    font-weight: 600;
    color: #8E95A3;
    letter-spacing: 1.4px;
}

QLabel#timerDisplay {
    font-size: 64px;
    font-weight: 700;
    color: #F5F7FA;
    font-family: "Cascadia Mono", "Consolas", "Segoe UI", monospace;
}

QLabel#reasonLabel {
    font-size: 12px;
    color: #A2AAB8;
}

QLabel#poseLabel {
    font-size: 11px;
    color: #777E8C;
}

QLabel#statValue {
    font-size: 18px;
    font-weight: 700;
    color: #ECEEF2;
}

QLabel#statCaption {
    font-size: 11px;
    color: #828A98;
}

QLabel#footerMetric {
    font-size: 11px;
    color: #939AA8;
}

QPushButton {
    background-color: #242730;
    color: #E8EAED;
    border: 1px solid #323642;
    border-radius: 8px;
    padding: 8px 16px;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #2D313C;
    border-color: #414756;
}

QPushButton:pressed {
    background-color: #1E2129;
}

QPushButton:disabled {
    color: #5D6472;
    background-color: #1A1C21;
    border-color: #242730;
}

QPushButton#primaryBtn {
    background-color: #E6E9EF;
    color: #121316;
    border: 1px solid #E6E9EF;
    padding: 9px 22px;
}

QPushButton#primaryBtn:hover {
    background-color: #FFFFFF;
}

QPushButton#subtleBtn {
    background-color: transparent;
    color: #A4ACB9;
    border: 1px solid #2A2E38;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 500;
}

QPushButton#subtleBtn:hover {
    background-color: #20232B;
    color: #ECEEF2;
}

QPushButton#subtleBtn:checked {
    background-color: #252A34;
    color: #F3F5F8;
    border-color: #454D5E;
}

QPushButton#unloadBtn {
    background-color: #20232B;
    color: #C2C8D4;
    border: 1px solid #313643;
    border-radius: 6px;
    padding: 4px 10px;
    font-size: 11px;
    font-weight: 500;
}

QPushButton#unloadBtn:hover {
    background-color: #2A2E38;
    color: #FFFFFF;
}

QSpinBox, QDoubleSpinBox, QLineEdit {
    background-color: #121316;
    color: #ECEEF2;
    border: 1px solid #2D313C;
    border-radius: 6px;
    padding: 4px 8px;
}

QCheckBox {
    color: #D5D9E2;
    spacing: 8px;
}

QSlider::groove:horizontal {
    height: 4px;
    background: #2C303A;
    border-radius: 2px;
}

QSlider::handle:horizontal {
    background: #DCE0E8;
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}

QScrollArea {
    border: none;
    background-color: transparent;
}
"""

STATUS_PILL_STYLES: dict[AlertState, tuple[str, str, str]] = {
    # state: (bg, text, border)
    AlertState.IDLE: ("#22252D", "#959CA9", "#303440"),
    AlertState.PAUSED: ("#252730", "#B5BBC7", "#383C4A"),
    AlertState.BREAK: ("#1D2033", "#A4ACE3", "#313659"),
    AlertState.FOCUSED: ("#172B21", "#6ED298", "#264C39"),
    AlertState.CHECKING: ("#182536", "#7FB6EC", "#28405C"),
    AlertState.WARNING: ("#332714", "#EAB85E", "#59431F"),
    AlertState.ALARM: ("#3B191D", "#F2747B", "#732A31"),
}


def format_mm_ss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def format_duration_short(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {mins:02d}m"
    if mins > 0:
        return f"{mins}m {secs:02d}s"
    return f"{secs}s"


class _BootstrapHealthWorker(QThread):
    """Non-blocking startup check (and optional silent `ollama serve` bootstrap)."""

    status_message = pyqtSignal(str)
    finished_health = pyqtSignal(object)  # OllamaHealth

    def __init__(
        self,
        bootstrapper: OllamaBootstrapper,
        auto_start_server: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._bootstrapper = bootstrapper
        self._auto_start_server = auto_start_server

    def run(self) -> None:
        if self._auto_start_server:
            health = self._bootstrapper.ensure_server_running(
                wait_timeout_s=15.0,
                status_callback=self.status_message.emit,
            )
        else:
            judge = OllamaJudge(
                base_url=self._bootstrapper.base_url,
                model=self._bootstrapper.model,
            )
            health = judge.check_health(timeout_s=2.0)
        self.finished_health.emit(health)


class _PullModelWorker(QThread):
    status_message = pyqtSignal(str)
    finished_pull = pyqtSignal(bool)

    def __init__(self, bootstrapper: OllamaBootstrapper, model: str, parent=None) -> None:
        super().__init__(parent)
        self._bootstrapper = bootstrapper
        self._model = model

    def run(self) -> None:
        ok = self._bootstrapper.pull_model_if_missing(
            model=self._model, status_callback=self.status_message.emit
        )
        self.finished_pull.emit(ok)


class _JudgeWorker(QThread):
    """Runs a single Stage 2 Ollama VLM inference off the UI thread."""

    result_ready = pyqtSignal(object, str, int)  # (JudgeResult, check_kind, session_gen)

    def __init__(
        self,
        judge: OllamaJudge,
        frame: np.ndarray,
        check_kind: str,
        session_gen: int,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._judge = judge
        self._frame = frame
        self._check_kind = check_kind
        self._session_gen = session_gen

    def run(self) -> None:
        res = self._judge.judge_frame(self._frame)
        self.result_ready.emit(res, self._check_kind, self._session_gen)


class _UnloadWorker(QThread):
    """Sends keep_alive=0 to Ollama off the UI thread."""

    finished_unload = pyqtSignal(bool)

    def __init__(self, judge: OllamaJudge, parent=None) -> None:
        super().__init__(parent)
        self._judge = judge

    def run(self) -> None:
        ok = self._judge.unload_model()
        self.finished_unload.emit(ok)


class MainWindow(QMainWindow):
    """FocusSiren minimalist dark-mode desktop window."""

    def __init__(
        self,
        auto_bootstrap_ollama: bool = True,
        enable_audio: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("FocusSiren")
        self.setMinimumSize(480, 620)
        self.resize(520, 680)

        self._process = psutil.Process(os.getpid())
        self.config = TimerConfig()
        self.state_machine = FocusStateMachine(config=self.config)
        self.ollama_judge = OllamaJudge(
            base_url=DEFAULT_OLLAMA_URL,
            model=DEFAULT_MODEL,
            timeout_s=8.0,
            cold_start_timeout_s=30.0,
            auto_fallback_on_404=True,
        )
        self.bootstrapper = OllamaBootstrapper(
            base_url=DEFAULT_OLLAMA_URL, model=DEFAULT_MODEL
        )
        self.alarm = AlarmEngine(
            volume=0.85,
            escalating_volume=True,
            tts_enabled=False,
            enable_audio=enable_audio,
        )

        self._gatekeeper: Optional[GatekeeperThread] = None
        self._active_workers: list[QThread] = []
        self._vlm_busy: bool = False
        self._health_checking: bool = False
        self._session_gen: int = 0
        self._user_set_model: bool = False
        self._ignore_yaw: bool = True
        self._detect_hands: bool = True
        self._camera_fps: float = DEFAULT_FPS
        self._pitch_drop_threshold_deg: float = DEFAULT_PITCH_DROP_THRESHOLD_DEG
        self._saved_baseline_pitch: Optional[float] = None
        self._saved_baseline_yaw: Optional[float] = None
        self._last_latency_ms: Optional[float] = None
        self._last_tick_at: float = time.monotonic()
        self._auto_bootstrap_ollama = auto_bootstrap_ollama
        self._shutdown_done = False

        self._build_ui()
        self.setStyleSheet(DARK_STYLESHEET)
        self._refresh_ui()

        # 250ms timer for responsive countdown, warning strike-2 checks, and stats
        self._tick_timer = QTimer(self)
        self._tick_timer.setInterval(250)
        self._tick_timer.timeout.connect(self._on_tick)
        self._tick_timer.start()

        # 2s timer for live Python app RAM display
        self._ram_timer = QTimer(self)
        self._ram_timer.setInterval(2000)
        self._ram_timer.timeout.connect(self._update_ram_metric)
        self._ram_timer.start()
        self._update_ram_metric()

        # Non-blocking Ollama check / auto-start on launch
        if auto_bootstrap_ollama:
            QTimer.singleShot(150, lambda: self._check_ollama_health(auto_start=True))
        else:
            self.ollama_status_label.setText("Ollama check deferred")

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)

        outer_layout = QVBoxLayout(root)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)

        # Scrollable main body
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        body.setObjectName("root")
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(24, 20, 24, 18)
        body_layout.setSpacing(14)
        scroll.setWidget(body)
        outer_layout.addWidget(scroll, stretch=1)

        # --- Top Header ---
        header_row = QHBoxLayout()
        title_label = QLabel("FocusSiren")
        title_label.setObjectName("appTitle")
        header_row.addWidget(title_label)
        header_row.addStretch()

        self.ollama_status_label = QLabel("Checking Ollama...")
        self.ollama_status_label.setObjectName("footerMetric")
        header_row.addWidget(self.ollama_status_label)

        self.pull_model_btn = QPushButton("Pull Model")
        self.pull_model_btn.setObjectName("unloadBtn")
        self.pull_model_btn.setVisible(False)
        self.pull_model_btn.clicked.connect(self._on_pull_model_clicked)
        header_row.addWidget(self.pull_model_btn)
        body_layout.addLayout(header_row)

        # --- Main Timer Card ---
        timer_card = QFrame()
        timer_card.setObjectName("card")
        tc_layout = QVBoxLayout(timer_card)
        tc_layout.setContentsMargins(24, 24, 24, 22)
        tc_layout.setSpacing(12)

        self.phase_label = QLabel("FOCUS · CYCLE 1 OF 4")
        self.phase_label.setObjectName("phaseLabel")
        self.phase_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tc_layout.addWidget(self.phase_label)

        self.timer_label = QLabel("25:00")
        self.timer_label.setObjectName("timerDisplay")
        self.timer_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tc_layout.addWidget(self.timer_label)

        # Status Pill
        pill_row = QHBoxLayout()
        pill_row.addStretch()
        self.status_pill = QLabel("IDLE")
        self.status_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_pill.setMinimumWidth(116)
        pill_row.addWidget(self.status_pill)
        pill_row.addStretch()
        tc_layout.addLayout(pill_row)

        # Last VLM reason & Stage 1 pose line
        self.reason_label = QLabel("Ready to focus · 100% local & offline")
        self.reason_label.setObjectName("reasonLabel")
        self.reason_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.reason_label.setWordWrap(True)
        tc_layout.addWidget(self.reason_label)

        self.pose_label = QLabel("Webcam inactive")
        self.pose_label.setObjectName("poseLabel")
        self.pose_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tc_layout.addWidget(self.pose_label)

        # Primary Controls
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(10)
        ctrl_row.addStretch()

        self.start_pause_btn = QPushButton("Start Focus")
        self.start_pause_btn.setObjectName("primaryBtn")
        self.start_pause_btn.setMinimumWidth(132)
        self.start_pause_btn.clicked.connect(self._on_start_pause)
        ctrl_row.addWidget(self.start_pause_btn)

        self.reset_btn = QPushButton("Reset")
        self.reset_btn.clicked.connect(self._on_reset)
        ctrl_row.addWidget(self.reset_btn)

        self.skip_btn = QPushButton("Skip Phase")
        self.skip_btn.clicked.connect(self._on_skip_phase)
        ctrl_row.addWidget(self.skip_btn)

        ctrl_row.addStretch()
        tc_layout.addLayout(ctrl_row)

        # Secondary Toggles
        toggles_row = QHBoxLayout()
        toggles_row.setSpacing(8)
        toggles_row.addStretch()

        self.calibrate_btn = QPushButton("Calibrate Pose")
        self.calibrate_btn.setObjectName("subtleBtn")
        self.calibrate_btn.setToolTip(
            "Record your current head angle as focused (ideal for vertical/angled 2nd-monitor webcams)"
        )
        self.calibrate_btn.clicked.connect(self._on_calibrate_pose)
        toggles_row.addWidget(self.calibrate_btn)

        self.check_now_btn = QPushButton("Check Now")
        self.check_now_btn.setObjectName("subtleBtn")
        self.check_now_btn.setToolTip(
            "Immediately capture a frame and test Stage 2 Ollama phone detection"
        )
        self.check_now_btn.clicked.connect(self._on_check_now)
        toggles_row.addWidget(self.check_now_btn)

        self.preview_toggle_btn = QPushButton("Webcam Preview")
        self.preview_toggle_btn.setObjectName("subtleBtn")
        self.preview_toggle_btn.setCheckable(True)
        self.preview_toggle_btn.toggled.connect(self._on_preview_toggled)
        toggles_row.addWidget(self.preview_toggle_btn)

        self.settings_toggle_btn = QPushButton("Settings")
        self.settings_toggle_btn.setObjectName("subtleBtn")
        self.settings_toggle_btn.setCheckable(True)
        self.settings_toggle_btn.toggled.connect(self._on_settings_toggled)
        toggles_row.addWidget(self.settings_toggle_btn)

        toggles_row.addStretch()
        tc_layout.addLayout(toggles_row)

        body_layout.addWidget(timer_card)

        # --- Toggleable Webcam Preview Card (Hidden by Default) ---
        self.preview_card = QFrame()
        self.preview_card.setObjectName("card")
        self.preview_card.setVisible(False)
        pv_layout = QVBoxLayout(self.preview_card)
        pv_layout.setContentsMargins(16, 14, 16, 14)
        pv_layout.setSpacing(8)

        self.preview_image_label = QLabel("Start a Focus session to view live head-pose overlay")
        self.preview_image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_image_label.setMinimumSize(320, 240)
        self.preview_image_label.setStyleSheet(
            "background-color: #101114; border-radius: 8px; color: #747B89; font-size: 12px;"
        )
        pv_layout.addWidget(self.preview_image_label, alignment=Qt.AlignmentFlag.AlignCenter)

        privacy_note = QLabel("Processed in RAM only · Never saved to disk · Released on Break/Pause")
        privacy_note.setObjectName("poseLabel")
        privacy_note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pv_layout.addWidget(privacy_note)
        body_layout.addWidget(self.preview_card)

        # --- Collapsible Settings Drawer (Hidden by Default) ---
        self.settings_card = QFrame()
        self.settings_card.setObjectName("card")
        self.settings_card.setVisible(False)
        self._build_settings_drawer(self.settings_card)
        body_layout.addWidget(self.settings_card)

        # --- Session Summary Panel ---
        stats_card = QFrame()
        stats_card.setObjectName("card")
        stats_outer = QVBoxLayout(stats_card)
        stats_outer.setContentsMargins(16, 14, 16, 14)
        stats_outer.setSpacing(10)

        stats_header = QLabel("SESSION SUMMARY")
        stats_header.setObjectName("phaseLabel")
        stats_outer.addWidget(stats_header)

        tiles_row = QHBoxLayout()
        tiles_row.setSpacing(10)

        self.stat_focus_val, tile1 = self._make_stat_tile("0s", "Total Focus")
        self.stat_distractions_val, tile2 = self._make_stat_tile("0", "Distractions Caught")
        self.stat_streak_val, tile3 = self._make_stat_tile("0s", "Longest Streak")

        tiles_row.addWidget(tile1)
        tiles_row.addWidget(tile2)
        tiles_row.addWidget(tile3)
        stats_outer.addLayout(tiles_row)
        body_layout.addWidget(stats_card)

        body_layout.addStretch()

        # --- Footer Status Bar ---
        footer = QFrame()
        footer.setObjectName("footer")
        footer_layout = QHBoxLayout(footer)
        footer_layout.setContentsMargins(16, 8, 16, 8)
        footer_layout.setSpacing(14)

        self.ram_label = QLabel("RAM: — MB")
        self.ram_label.setObjectName("footerMetric")
        footer_layout.addWidget(self.ram_label)

        self.latency_label = QLabel("VLM: — ms")
        self.latency_label.setObjectName("footerMetric")
        footer_layout.addWidget(self.latency_label)

        footer_layout.addStretch()

        self.unload_vram_btn = QPushButton("Unload Model from VRAM")
        self.unload_vram_btn.setObjectName("unloadBtn")
        self.unload_vram_btn.clicked.connect(self._on_manual_unload_vram)
        footer_layout.addWidget(self.unload_vram_btn)

        outer_layout.addWidget(footer)

    def _make_stat_tile(self, value: str, caption: str) -> tuple[QLabel, QFrame]:
        tile = QFrame()
        tile.setObjectName("statTile")
        layout = QVBoxLayout(tile)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(2)

        val_lbl = QLabel(value)
        val_lbl.setObjectName("statValue")
        val_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)

        cap_lbl = QLabel(caption)
        cap_lbl.setObjectName("statCaption")
        cap_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)

        layout.addWidget(val_lbl)
        layout.addWidget(cap_lbl)
        return val_lbl, tile

    def _build_settings_drawer(self, container: QFrame) -> None:
        form = QFormLayout(container)
        form.setContentsMargins(18, 16, 18, 16)
        form.setSpacing(10)

        # Pomodoro settings
        self.focus_spin = QSpinBox()
        self.focus_spin.setRange(1, 180)
        self.focus_spin.setValue(self.config.focus_minutes)
        self.focus_spin.setSuffix(" min")
        self.focus_spin.valueChanged.connect(self._apply_settings)
        form.addRow("Focus Duration", self.focus_spin)

        self.short_break_spin = QSpinBox()
        self.short_break_spin.setRange(1, 60)
        self.short_break_spin.setValue(self.config.short_break_minutes)
        self.short_break_spin.setSuffix(" min")
        self.short_break_spin.valueChanged.connect(self._apply_settings)
        form.addRow("Short Break", self.short_break_spin)

        self.long_break_spin = QSpinBox()
        self.long_break_spin.setRange(1, 90)
        self.long_break_spin.setValue(self.config.long_break_minutes)
        self.long_break_spin.setSuffix(" min")
        self.long_break_spin.valueChanged.connect(self._apply_settings)
        form.addRow("Long Break", self.long_break_spin)

        self.cycles_spin = QSpinBox()
        self.cycles_spin.setRange(1, 12)
        self.cycles_spin.setValue(self.config.cycles_before_long_break)
        self.cycles_spin.valueChanged.connect(self._apply_settings)
        form.addRow("Cycles Before Long Break", self.cycles_spin)

        # AI settings
        self.model_input = QLineEdit(self.ollama_judge.model)
        self.model_input.editingFinished.connect(self._apply_settings)
        form.addRow("Ollama Vision Model", self.model_input)

        self.fallback_spin = QDoubleSpinBox()
        self.fallback_spin.setRange(3.0, 120.0)
        self.fallback_spin.setSingleStep(1.0)
        self.fallback_spin.setValue(self.config.fallback_interval_s)
        self.fallback_spin.setSuffix(" s")
        self.fallback_spin.valueChanged.connect(self._apply_settings)
        form.addRow("Upright Fallback Interval", self.fallback_spin)

        self.confirm_delay_spin = QDoubleSpinBox()
        self.confirm_delay_spin.setRange(0.5, 10.0)
        self.confirm_delay_spin.setSingleStep(0.5)
        self.confirm_delay_spin.setValue(self.config.confirm_delay_s)
        self.confirm_delay_spin.setSuffix(" s")
        self.confirm_delay_spin.valueChanged.connect(self._apply_settings)
        form.addRow("2-Strike Confirm Wait", self.confirm_delay_spin)

        self.pitch_drop_spin = QDoubleSpinBox()
        self.pitch_drop_spin.setRange(5.0, 45.0)
        self.pitch_drop_spin.setSingleStep(1.0)
        self.pitch_drop_spin.setValue(self._pitch_drop_threshold_deg)
        self.pitch_drop_spin.setSuffix(" °")
        self.pitch_drop_spin.valueChanged.connect(self._apply_settings)
        form.addRow("Look-Down Drop (vs Baseline)", self.pitch_drop_spin)

        self.fps_spin = QSpinBox()
        self.fps_spin.setRange(3, 30)
        self.fps_spin.setValue(int(self._camera_fps))
        self.fps_spin.setSuffix(" FPS")
        self.fps_spin.valueChanged.connect(self._apply_settings)
        form.addRow("Webcam / Stage 1 FPS", self.fps_spin)

        self.pitch_only_checkbox = QCheckBox(
            "Pitch-Only Mode (ignore left/right multi-monitor turns)"
        )
        self.pitch_only_checkbox.setChecked(self._ignore_yaw)
        self.pitch_only_checkbox.toggled.connect(self._apply_settings)
        form.addRow("", self.pitch_only_checkbox)

        self.hand_detect_checkbox = QCheckBox(
            "Hand Phone-Grip Detection (MediaPipe HandLandmarker)"
        )
        self.hand_detect_checkbox.setChecked(self._detect_hands)
        self.hand_detect_checkbox.toggled.connect(self._apply_settings)
        form.addRow("", self.hand_detect_checkbox)

        # Alarm settings
        vol_row = QHBoxLayout()
        self.volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setValue(int(self.alarm.volume * 100))
        self.volume_slider.valueChanged.connect(self._on_volume_changed)
        self.volume_pct_label = QLabel(f"{int(self.alarm.volume * 100)}%")
        self.volume_pct_label.setMinimumWidth(36)
        vol_row.addWidget(self.volume_slider)
        vol_row.addWidget(self.volume_pct_label)
        form.addRow("Alarm Volume", vol_row)

        self.escalating_checkbox = QCheckBox("Escalating Volume (ramps 50% → 100%)")
        self.escalating_checkbox.setChecked(self.alarm.escalating_volume)
        self.escalating_checkbox.toggled.connect(self._apply_settings)
        form.addRow("", self.escalating_checkbox)

        self.tts_checkbox = QCheckBox("Offline TTS Reprimand (pyttsx3)")
        self.tts_checkbox.setChecked(self.alarm.tts_enabled)
        self.tts_checkbox.toggled.connect(self._apply_settings)
        form.addRow("", self.tts_checkbox)

        audio_row = QHBoxLayout()
        self.custom_audio_label = QLabel("Default synthetic siren")
        self.custom_audio_label.setObjectName("footerMetric")
        choose_btn = QPushButton("Choose .wav/.mp3")
        choose_btn.setObjectName("unloadBtn")
        choose_btn.clicked.connect(self._on_choose_audio)
        clear_btn = QPushButton("Default")
        clear_btn.setObjectName("unloadBtn")
        clear_btn.clicked.connect(self._on_clear_audio)
        audio_row.addWidget(self.custom_audio_label, stretch=1)
        audio_row.addWidget(choose_btn)
        audio_row.addWidget(clear_btn)
        form.addRow("Alarm Sound", audio_row)

    # ------------------------------------------------------------------
    # Settings & Controls Handlers
    # ------------------------------------------------------------------
    def _apply_settings(self) -> None:
        new_cfg = TimerConfig(
            focus_minutes=self.focus_spin.value(),
            short_break_minutes=self.short_break_spin.value(),
            long_break_minutes=self.long_break_spin.value(),
            cycles_before_long_break=self.cycles_spin.value(),
            confirm_delay_s=self.confirm_delay_spin.value(),
            recovery_hold_s=self.config.recovery_hold_s,
            fallback_interval_s=self.fallback_spin.value(),
        )
        self.config = new_cfg
        self.state_machine.update_config(new_cfg)

        model_name = self.model_input.text().strip() or DEFAULT_MODEL
        if model_name != self.ollama_judge.model:
            self._user_set_model = True
            self.ollama_judge.auto_fallback_on_404 = False
            self.ollama_judge.set_model(model_name)
            self.bootstrapper.model = model_name
            self._check_ollama_health(auto_start=False)

        self._pitch_drop_threshold_deg = self.pitch_drop_spin.value()
        self._camera_fps = float(self.fps_spin.value())
        self._ignore_yaw = self.pitch_only_checkbox.isChecked()
        self._detect_hands = self.hand_detect_checkbox.isChecked()

        self.alarm.escalating_volume = self.escalating_checkbox.isChecked()
        self.alarm.tts_enabled = self.tts_checkbox.isChecked()

        if self._gatekeeper is not None:
            self._gatekeeper.update_thresholds(
                fps=self._camera_fps,
                fallback_interval_s=self.config.fallback_interval_s,
                pitch_drop_threshold_deg=self._pitch_drop_threshold_deg,
                ignore_yaw=self._ignore_yaw,
                detect_hands=self._detect_hands,
            )

        self._refresh_ui()

    def _on_calibrate_pose(self) -> None:
        self._saved_baseline_pitch = None
        self._saved_baseline_yaw = None
        if self._gatekeeper is not None and self._gatekeeper.isRunning():
            self._gatekeeper.request_calibration()
            self.pose_label.setText(
                "Calibrating focused pose... look normally at your monitor for 1s"
            )
        else:
            self.pose_label.setText("Will calibrate automatically when Focus starts")

    def _on_check_now(self) -> None:
        if not self.state_machine.is_monitoring_active:
            print("[FocusSiren] Check Now ignored: start Focus first", flush=True)
            self.reason_label.setText("Start Focus first to run a live check")
            return
        frame = (
            self._gatekeeper.get_latest_frame()
            if self._gatekeeper is not None
            else None
        )
        if frame is None:
            print("[FocusSiren] Check Now ignored: no webcam frame yet", flush=True)
            self.reason_label.setText("Waiting for webcam frame...")
            return
        print(
            f"[FocusSiren] Manual Check Now triggered (model={self.ollama_judge.model})",
            flush=True,
        )
        action = self.state_machine.on_fallback_check()
        if action.request_vlm_check:
            self._handle_action(action, frame=frame)
            self._refresh_ui()

    def _on_volume_changed(self, value: int) -> None:
        self.volume_pct_label.setText(f"{value}%")
        self.alarm.set_volume(value / 100.0)

    def _on_choose_audio(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Custom Alarm Audio",
            "",
            "Audio Files (*.wav *.mp3 *.ogg)",
        )
        if path and self.alarm.set_custom_audio(path):
            self.custom_audio_label.setText(Path(path).name)

    def _on_clear_audio(self) -> None:
        self.alarm.set_custom_audio(None)
        self.custom_audio_label.setText("Default synthetic siren")

    def _on_preview_toggled(self, checked: bool) -> None:
        self.preview_card.setVisible(checked)
        if self._gatekeeper is not None:
            self._gatekeeper.set_preview_enabled(checked)
        if not checked:
            self.preview_image_label.setPixmap(QPixmap())
            self.preview_image_label.setText(
                "Start a Focus session to view live head-pose overlay"
            )

    def _on_settings_toggled(self, checked: bool) -> None:
        self.settings_card.setVisible(checked)

    def _on_start_pause(self) -> None:
        if self.state_machine.phase == PomodoroPhase.IDLE or self.state_machine.is_paused:
            action = self.state_machine.start()
            if self.state_machine.phase == PomodoroPhase.FOCUS:
                self._check_ollama_health(auto_start=self._auto_bootstrap_ollama)
        else:
            action = self.state_machine.pause()
        self._last_tick_at = time.monotonic()
        self._handle_action(action)
        self._refresh_ui()

    def _on_reset(self) -> None:
        action = self.state_machine.reset()
        self._handle_action(action)
        self._refresh_ui()

    def _on_skip_phase(self) -> None:
        action = self.state_machine.skip_phase()
        self._last_tick_at = time.monotonic()
        self._handle_action(action)
        self._refresh_ui()

    # ------------------------------------------------------------------
    # State Machine Action Execution
    # ------------------------------------------------------------------
    def _on_tick(self) -> None:
        now = time.monotonic()
        dt = min(max(now - self._last_tick_at, 0.0), 2.0)
        self._last_tick_at = now
        action = self.state_machine.tick(dt)
        self._handle_action(action)
        self._refresh_ui()

    def _handle_action(
        self, action: StateAction, frame: Optional[np.ndarray] = None
    ) -> None:
        if action.stop_alarm:
            self.alarm.stop()

        if action.stop_monitoring:
            self._session_gen += 1
            self._vlm_busy = False
            self._stop_gatekeeper()

        if action.unload_vram:
            self._unload_vram_async()

        if action.start_monitoring:
            self._start_gatekeeper()

        if action.start_alarm:
            print(
                f"[FocusSiren] ALARM STARTED: {action.alarm_reason}",
                flush=True,
            )
            self.alarm.start(action.alarm_reason)

        if action.stop_alarm and not action.stop_monitoring:
            print("[FocusSiren] ALARM CLEARED (back on task)", flush=True)

        if action.request_vlm_check and action.check_kind:
            target_frame = frame
            if target_frame is None and self._gatekeeper is not None:
                target_frame = self._gatekeeper.get_latest_frame()
            if target_frame is not None:
                self._dispatch_vlm_check(target_frame, action.check_kind)
            else:
                # No camera frame available yet; safely treat as non-distracted
                fallback_action = self.state_machine.on_vlm_result(
                    False, "No webcam frame available"
                )
                self._handle_action(fallback_action)

    # ------------------------------------------------------------------
    # Stage 1 Gatekeeper Lifecycle
    # ------------------------------------------------------------------
    def _start_gatekeeper(self) -> None:
        if self._gatekeeper is not None and self._gatekeeper.isRunning():
            return
        gk = GatekeeperThread(
            fps=self._camera_fps,
            fallback_interval_s=self.config.fallback_interval_s,
            suspicious_hold_s=self.config.suspicious_hold_s,
            pitch_drop_threshold_deg=self._pitch_drop_threshold_deg,
            ignore_yaw=self._ignore_yaw,
            detect_hands=self._detect_hands,
            baseline_pitch_deg=self._saved_baseline_pitch,
            baseline_yaw_deg=self._saved_baseline_yaw,
            parent=self,
        )
        gk.set_preview_enabled(self.preview_toggle_btn.isChecked())
        gk.posture_updated.connect(self._on_posture_updated)
        gk.suspicious_posture.connect(self._on_suspicious_posture)
        gk.fallback_check.connect(self._on_fallback_check)
        gk.preview_frame.connect(self._on_preview_frame)
        gk.camera_error.connect(self._on_camera_error)
        self._gatekeeper = gk
        gk.start()
        self.pose_label.setText(
            "Webcam active · Auto-calibrating focused pose (~1s)..."
            if self._saved_baseline_pitch is None
            else f"Webcam active · Baseline pitch {self._saved_baseline_pitch:+.0f}°"
        )

    def _stop_gatekeeper(self) -> None:
        if self._gatekeeper is not None:
            bp, by = self._gatekeeper.get_baseline()
            if bp is not None:
                self._saved_baseline_pitch = bp
                self._saved_baseline_yaw = by
            self._gatekeeper.stop_monitoring()
            self._gatekeeper = None
        self.pose_label.setText("Webcam inactive (released)")
        if self.preview_card.isVisible():
            self.preview_image_label.setPixmap(QPixmap())
            self.preview_image_label.setText("Webcam paused / released")

    def _on_posture_updated(self, status: PoseStatus) -> None:
        if not self.state_machine.is_monitoring_active:
            return
        if status.calibrated:
            self._saved_baseline_pitch = status.baseline_pitch_deg
            self._saved_baseline_yaw = status.baseline_yaw_deg

        if status.face_present:
            hand_txt = "Hand: Phone grip" if status.hand_phone_pose else "Hand: Clear"
            cal_txt = (
                f"Δ{status.rel_pitch_deg:+.0f}° vs {status.baseline_pitch_deg:+.0f}°"
                if status.calibrated
                else "Calibrating..."
            )
            self.pose_label.setText(
                f"{status.suspicious_reason} · Pitch {status.pitch_deg:+.0f}° ({cal_txt}) · {hand_txt}"
            )
        else:
            hand_txt = " · Hand: Phone grip" if status.hand_phone_pose else ""
            self.pose_label.setText(f"No face detected in frame{hand_txt}")

        action = self.state_machine.on_posture_update(is_focused=not status.is_suspicious)
        if action.request_vlm_check or action.stop_alarm:
            self._handle_action(action)
            self._refresh_ui()

    def _on_suspicious_posture(self, frame: np.ndarray, status: PoseStatus) -> None:
        action = self.state_machine.on_suspicious_posture()
        if action.request_vlm_check:
            print(
                f"[FocusSiren] Stage 1 suspicious -> VLM ({status.suspicious_reason}, "
                f"dPitch={status.rel_pitch_deg:+.1f}°, hand={status.hand_phone_pose})",
                flush=True,
            )
            self._handle_action(action, frame=frame)
            self._refresh_ui()

    def _on_fallback_check(self, frame: np.ndarray, status: PoseStatus) -> None:
        action = self.state_machine.on_fallback_check()
        if action.request_vlm_check:
            print(
                f"[FocusSiren] Stage 1 fallback timer -> VLM "
                f"(dPitch={status.rel_pitch_deg:+.1f}°, hand={status.hand_phone_pose})",
                flush=True,
            )
            self._handle_action(action, frame=frame)
            self._refresh_ui()

    def _on_preview_frame(self, qimg: QImage, _status: PoseStatus) -> None:
        if self.preview_card.isVisible():
            self.preview_image_label.setPixmap(QPixmap.fromImage(qimg))

    def _on_camera_error(self, message: str) -> None:
        self.pose_label.setText(message)

    # ------------------------------------------------------------------
    # Stage 2 Ollama Workers
    # ------------------------------------------------------------------
    def _track_worker(self, worker: QThread) -> None:
        self._active_workers.append(worker)

        def _cleanup() -> None:
            if worker in self._active_workers:
                self._active_workers.remove(worker)

        worker.finished.connect(_cleanup)

    def _check_ollama_health(self, auto_start: bool = False) -> None:
        if self._health_checking:
            return
        self._health_checking = True
        worker = _BootstrapHealthWorker(
            self.bootstrapper, auto_start_server=auto_start, parent=self
        )
        worker.status_message.connect(self.ollama_status_label.setText)
        worker.finished_health.connect(self._on_health_result)
        self._track_worker(worker)
        worker.start()

    def _on_health_result(self, health: OllamaHealth) -> None:
        self._health_checking = False
        print(
            f"[FocusSiren] Health: reachable={health.reachable} model={self.ollama_judge.model} "
            f"available={health.model_available} installed={health.available_models} "
            f"recommended={health.recommended_model}",
            flush=True,
        )
        # If default model isn't pulled yet, auto-switch to an installed local vision
        # model (e.g. gemma4:e4b) so FocusSiren works out of the box with zero 404s.
        if (
            health.reachable
            and not health.model_available
            and not self._user_set_model
            and health.recommended_model
        ):
            rec = health.recommended_model
            self.ollama_judge.set_model(rec)
            self.bootstrapper.model = rec
            self.model_input.blockSignals(True)
            self.model_input.setText(rec)
            self.model_input.blockSignals(False)
            self.ollama_status_label.setText(f"Ollama ready ({rec} · auto)")
            self.pull_model_btn.setVisible(False)
            print(f"[FocusSiren] Auto-selected vision model: {rec}", flush=True)
            return

        self.ollama_status_label.setText(health.message)
        self.pull_model_btn.setVisible(health.reachable and not health.model_available)

    def _on_pull_model_clicked(self) -> None:
        self.pull_model_btn.setEnabled(False)
        worker = _PullModelWorker(self.bootstrapper, self.ollama_judge.model, parent=self)
        worker.status_message.connect(self.ollama_status_label.setText)
        worker.finished_pull.connect(self._on_pull_finished)
        self._track_worker(worker)
        worker.start()

    def _on_pull_finished(self, ok: bool) -> None:
        self.pull_model_btn.setEnabled(True)
        if ok:
            self._check_ollama_health(auto_start=False)
        else:
            self.ollama_status_label.setText(
                f"Failed to pull {self.ollama_judge.model}. Run `ollama pull {self.ollama_judge.model}` manually."
            )

    def _dispatch_vlm_check(self, frame: np.ndarray, check_kind: str) -> None:
        if self._vlm_busy:
            return
        self._vlm_busy = True
        if not self.ollama_judge._model_warm:
            self.reason_label.setText(
                f"Loading {self.ollama_judge.model} into VRAM (first check)..."
            )
        worker = _JudgeWorker(
            self.ollama_judge, frame, check_kind, self._session_gen, parent=self
        )
        worker.result_ready.connect(self._on_vlm_worker_result)
        self._track_worker(worker)
        worker.start()

    def _on_vlm_worker_result(
        self, result: JudgeResult, check_kind: str, session_gen: int
    ) -> None:
        if session_gen != self._session_gen:
            # Stale response from before Pause/Reset/Skip — ignore completely
            return
        self._vlm_busy = False

        # Sync UI if 404 auto-fallback switched to an installed model
        if self.ollama_judge.model != self.model_input.text().strip():
            rec = self.ollama_judge.model
            self.bootstrapper.model = rec
            self.model_input.blockSignals(True)
            self.model_input.setText(rec)
            self.model_input.blockSignals(False)
            self.ollama_status_label.setText(f"Ollama ready ({rec} · auto)")
            self.pull_model_btn.setVisible(False)

        print(
            f"[FocusSiren] Stage 2 VLM ({check_kind}, {self.ollama_judge.model}): "
            f"distracted={result.distracted} reason={result.reason!r} "
            f"latency={result.latency_ms:.0f}ms error={result.error}",
            flush=True,
        )

        if result.latency_ms > 0:
            self._last_latency_ms = result.latency_ms
            self.latency_label.setText(f"VLM: {result.latency_ms:.0f} ms")

        if result.error:
            self.ollama_status_label.setText(f"Ollama warning: {result.reason}")

        action = self.state_machine.on_vlm_result(result.distracted, result.reason)
        self._handle_action(action)
        self._refresh_ui()

    def _on_manual_unload_vram(self) -> None:
        self.unload_vram_btn.setEnabled(False)
        self.unload_vram_btn.setText("Unloading...")
        self._unload_vram_async(manual=True)

    def _unload_vram_async(self, manual: bool = False) -> None:
        worker = _UnloadWorker(self.ollama_judge, parent=self)

        def _done(ok: bool) -> None:
            if manual:
                self.unload_vram_btn.setEnabled(True)
                self.unload_vram_btn.setText("Unload Model from VRAM")
                self.ollama_status_label.setText(
                    "Model unloaded from VRAM" if ok else "Unload skipped (Ollama offline)"
                )

        worker.finished_unload.connect(_done)
        self._track_worker(worker)
        worker.start()

    # ------------------------------------------------------------------
    # UI Refresh & Footer Metrics
    # ------------------------------------------------------------------
    def _update_ram_metric(self) -> None:
        try:
            rss_mb = self._process.memory_info().rss / (1024 * 1024)
            self.ram_label.setText(f"RAM: {rss_mb:.0f} MB")
        except Exception:
            pass

    def _refresh_ui(self) -> None:
        sm = self.state_machine
        # Countdown
        self.timer_label.setText(format_mm_ss(sm.remaining_seconds))

        # Phase header
        cycle_idx = (sm.stats.completed_focus_cycles % max(1, self.config.cycles_before_long_break)) + 1
        phase_text = sm.phase.value.replace("_", " ")
        if sm.phase == PomodoroPhase.IDLE:
            self.phase_label.setText(
                f"READY · CYCLE {cycle_idx} OF {self.config.cycles_before_long_break}"
            )
        else:
            self.phase_label.setText(
                f"{phase_text} · CYCLE {cycle_idx} OF {self.config.cycles_before_long_break}"
            )

        # Status pill styling
        bg, fg, border = STATUS_PILL_STYLES.get(
            sm.alert_state, ("#22252D", "#959CA9", "#303440")
        )
        self.status_pill.setText(sm.alert_state.value)
        self.status_pill.setStyleSheet(
            f"background-color: {bg}; color: {fg}; border: 1px solid {border}; "
            "border-radius: 12px; padding: 4px 14px; font-size: 11px; "
            "font-weight: 700; letter-spacing: 1.2px;"
        )

        # Last VLM reason
        if sm.alert_state == AlertState.CHECKING:
            if not self.ollama_judge._model_warm:
                self.reason_label.setText(
                    f"Loading {self.ollama_judge.model} into VRAM (first check)..."
                )
            else:
                self.reason_label.setText(
                    f"Checking with {self.ollama_judge.model}..."
                )
        elif sm.alert_state == AlertState.WARNING:
            self.reason_label.setText(
                f"Strike 1/2: {sm.last_vlm_reason or 'Possible phone'} · Confirming in {self.config.confirm_delay_s:.1f}s..."
            )
        elif sm.alert_state == AlertState.ALARM:
            self.reason_label.setText(
                f"ALARM (Strike 2/2): {sm.last_vlm_reason or 'Phone distraction'} · Put phone down & look at screen"
            )
        elif sm.last_vlm_reason:
            self.reason_label.setText(f"Last check: {sm.last_vlm_reason}")

        # Start / Pause button text
        if sm.phase == PomodoroPhase.IDLE:
            self.start_pause_btn.setText("Start Focus")
        elif sm.is_paused:
            self.start_pause_btn.setText("Resume")
        else:
            self.start_pause_btn.setText("Pause")

        # Session summary stats
        self.stat_focus_val.setText(format_duration_short(sm.stats.total_focus_seconds))
        self.stat_distractions_val.setText(str(sm.stats.distractions_caught))
        self.stat_streak_val.setText(format_duration_short(sm.stats.longest_streak_seconds))

    # ------------------------------------------------------------------
    # Clean Shutdown
    # ------------------------------------------------------------------
    def shutdown(self) -> None:
        """Stop threads, release webcam, silence alarm, and unload Ollama VRAM."""
        if self._shutdown_done:
            return
        self._shutdown_done = True

        self._tick_timer.stop()
        self._ram_timer.stop()
        self._stop_gatekeeper()
        self.alarm.shutdown()

        # Wait briefly for any active background workers
        for worker in list(self._active_workers):
            if worker.isRunning():
                worker.wait(1500)
        self._active_workers.clear()

        # Best-effort synchronous unload on exit if Ollama was bootstrapped
        if self._auto_bootstrap_ollama:
            self.ollama_judge.unload_model(timeout_s=1.5)
            self.bootstrapper.shutdown_if_spawned()

    def closeEvent(self, event: QCloseEvent) -> None:
        self.shutdown()
        super().closeEvent(event)
