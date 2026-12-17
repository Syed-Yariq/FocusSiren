"""Pomodoro timer, 2-strike distraction confirmation, and recovery hysteresis."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional


class PomodoroPhase(str, Enum):
    IDLE = "IDLE"
    FOCUS = "FOCUS"
    SHORT_BREAK = "SHORT_BREAK"
    LONG_BREAK = "LONG_BREAK"


class AlertState(str, Enum):
    IDLE = "IDLE"
    PAUSED = "PAUSED"
    BREAK = "BREAK"
    FOCUSED = "FOCUSED"
    CHECKING = "CHECKING"
    WARNING = "WARNING"
    ALARM = "ALARM"


@dataclass
class TimerConfig:
    focus_minutes: int = 25
    short_break_minutes: int = 5
    long_break_minutes: int = 15
    cycles_before_long_break: int = 4
    confirm_delay_s: float = 2.0
    recovery_hold_s: float = 1.5
    recovery_retry_cooldown_s: float = 2.0
    suspicious_hold_s: float = 1.5
    fallback_interval_s: float = 10.0


@dataclass
class StateAction:
    """Side effects requested by the state machine for the host app to execute."""

    request_vlm_check: bool = False
    check_kind: Optional[str] = None  # "strike1", "strike2", "recovery"
    start_alarm: bool = False
    stop_alarm: bool = False
    alarm_reason: str = ""
    unload_vram: bool = False
    start_monitoring: bool = False
    stop_monitoring: bool = False
    phase_changed: bool = False


@dataclass
class SessionStats:
    total_focus_seconds: float = 0.0
    distractions_caught: int = 0
    current_streak_seconds: float = 0.0
    longest_streak_seconds: float = 0.0
    completed_focus_cycles: int = 0


class FocusStateMachine:
    """Deterministic Pomodoro + 2-strike + hysteresis state machine.

    Uses an injectable monotonic clock so unit tests can advance time cleanly
    without sleeping.
    """

    def __init__(
        self,
        config: Optional[TimerConfig] = None,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.config: TimerConfig = config or TimerConfig()
        self._clock: Callable[[], float] = clock or time.monotonic

        self.phase: PomodoroPhase = PomodoroPhase.IDLE
        self.alert_state: AlertState = AlertState.IDLE
        self.is_paused: bool = False
        self.remaining_seconds: float = float(self.config.focus_minutes * 60)

        self.strikes: int = 0
        self.last_vlm_reason: str = ""
        self.stats: SessionStats = SessionStats()

        # Internal tracking timestamps & flags
        self._pending_check_kind: Optional[str] = None
        self._warning_started_at: Optional[float] = None
        self._recovery_focused_since: Optional[float] = None
        self._last_recovery_check_at: Optional[float] = None
        self._is_currently_focused_posture: bool = True

    @property
    def is_monitoring_active(self) -> bool:
        """Webcam/VLM detection is active ONLY during unpaused FOCUS phase."""
        return self.phase == PomodoroPhase.FOCUS and not self.is_paused

    @property
    def is_alarm_active(self) -> bool:
        return self.alert_state == AlertState.ALARM

    def update_config(self, config: TimerConfig) -> None:
        """Update timer and detection configuration."""
        self.config = config
        if self.phase == PomodoroPhase.IDLE:
            self.remaining_seconds = float(self.config.focus_minutes * 60)

    # ------------------------------------------------------------------
    # Pomodoro Controls
    # ------------------------------------------------------------------
    def start(self) -> StateAction:
        """Start a Focus session from IDLE, or resume if paused."""
        action = StateAction()
        if self.phase == PomodoroPhase.IDLE:
            self.phase = PomodoroPhase.FOCUS
            self.remaining_seconds = float(self.config.focus_minutes * 60)
            self.is_paused = False
            self._reset_detection_tracking()
            self.alert_state = AlertState.FOCUSED
            action.start_monitoring = True
            action.phase_changed = True
            return action

        if self.is_paused:
            self.is_paused = False
            if self.phase == PomodoroPhase.FOCUS:
                self._reset_detection_tracking()
                self.alert_state = AlertState.FOCUSED
                action.start_monitoring = True
            else:
                self.alert_state = AlertState.BREAK
            return action

        return action

    def pause(self) -> StateAction:
        """Pause the active phase, suppress detection, stop alarm, unload VRAM."""
        action = StateAction()
        if self.phase == PomodoroPhase.IDLE or self.is_paused:
            return action

        was_alarm = self.is_alarm_active
        self.is_paused = True
        self._reset_detection_tracking()
        self.alert_state = AlertState.PAUSED
        action.stop_monitoring = True
        action.unload_vram = True
        if was_alarm:
            action.stop_alarm = True
        return action

    def reset(self) -> StateAction:
        """Stop and reset timer back to IDLE, stopping alarm and unloading VRAM."""
        action = StateAction()
        was_alarm = self.is_alarm_active
        was_active = self.phase != PomodoroPhase.IDLE
        self.phase = PomodoroPhase.IDLE
        self.is_paused = False
        self.remaining_seconds = float(self.config.focus_minutes * 60)
        self._reset_detection_tracking()
        self.alert_state = AlertState.IDLE
        action.stop_monitoring = True
        action.unload_vram = True
        if was_alarm:
            action.stop_alarm = True
        if was_active:
            action.phase_changed = True
        return action

    def skip_phase(self) -> StateAction:
        """Advance immediately to the next Pomodoro phase."""
        if self.phase == PomodoroPhase.IDLE:
            return self.start()
        return self._transition_to_next_phase(completed_naturally=False)

    def _transition_to_next_phase(self, completed_naturally: bool) -> StateAction:
        action = StateAction(phase_changed=True)
        was_alarm = self.is_alarm_active

        if self.phase == PomodoroPhase.FOCUS:
            self.stats.completed_focus_cycles += 1
            if (
                self.config.cycles_before_long_break > 0
                and self.stats.completed_focus_cycles
                % self.config.cycles_before_long_break
                == 0
            ):
                self.phase = PomodoroPhase.LONG_BREAK
                self.remaining_seconds = float(self.config.long_break_minutes * 60)
            else:
                self.phase = PomodoroPhase.SHORT_BREAK
                self.remaining_seconds = float(self.config.short_break_minutes * 60)

            self.is_paused = False
            self._reset_detection_tracking()
            self.alert_state = AlertState.BREAK
            action.stop_monitoring = True
            action.unload_vram = True
            if was_alarm:
                action.stop_alarm = True
        else:
            # SHORT_BREAK or LONG_BREAK -> FOCUS
            self.phase = PomodoroPhase.FOCUS
            self.remaining_seconds = float(self.config.focus_minutes * 60)
            self.is_paused = False
            self._reset_detection_tracking()
            self.alert_state = AlertState.FOCUSED
            action.start_monitoring = True

        return action

    def tick(self, dt_seconds: float) -> StateAction:
        """Advance Pomodoro countdown, focus streak stats, and WARNING re-check timer."""
        action = StateAction()
        if dt_seconds < 0:
            return action

        if self.phase == PomodoroPhase.IDLE or self.is_paused:
            return action

        # Track focus metrics
        if self.phase == PomodoroPhase.FOCUS:
            self.stats.total_focus_seconds += dt_seconds
            if self.alert_state != AlertState.ALARM:
                self.stats.current_streak_seconds += dt_seconds
                if self.stats.current_streak_seconds > self.stats.longest_streak_seconds:
                    self.stats.longest_streak_seconds = self.stats.current_streak_seconds

        # Countdown
        self.remaining_seconds -= dt_seconds
        if self.remaining_seconds <= 0.0:
            self.remaining_seconds = 0.0
            return self._transition_to_next_phase(completed_naturally=True)

        # Check Strike-2 confirmation timer while in WARNING
        if (
            self.alert_state == AlertState.WARNING
            and self._warning_started_at is not None
            and self._pending_check_kind is None
        ):
            elapsed = self._clock() - self._warning_started_at
            if elapsed >= self.config.confirm_delay_s:
                self.alert_state = AlertState.CHECKING
                self._pending_check_kind = "strike2"
                action.request_vlm_check = True
                action.check_kind = "strike2"

        return action

    # ------------------------------------------------------------------
    # Detection & Anti-False-Positive Events
    # ------------------------------------------------------------------
    def on_suspicious_posture(self) -> StateAction:
        """Called when Stage 1 Gatekeeper flags suspicious posture >= 1.5s."""
        return self._trigger_initial_vlm_check()

    def on_fallback_check(self) -> StateAction:
        """Called on the periodic fallback timer to catch upright phone use."""
        return self._trigger_initial_vlm_check()

    def _trigger_initial_vlm_check(self) -> StateAction:
        action = StateAction()
        if not self.is_monitoring_active:
            return action
        if self.alert_state != AlertState.FOCUSED or self._pending_check_kind is not None:
            return action

        self.alert_state = AlertState.CHECKING
        self._pending_check_kind = "strike1"
        action.request_vlm_check = True
        action.check_kind = "strike1"
        return action

    def on_posture_update(self, is_focused: bool) -> StateAction:
        """Called regularly during Focus with Stage 1 posture status.

        During ALARM, enforces hysteresis: user must remain in focused posture
        continuously for >= recovery_hold_s (default 1.5s) before triggering a
        recovery verification check with Ollama.
        """
        action = StateAction()
        if not self.is_monitoring_active:
            return action

        self._is_currently_focused_posture = is_focused
        now = self._clock()

        if self.alert_state != AlertState.ALARM:
            self._recovery_focused_since = None
            return action

        if not is_focused:
            # User looked away again — reset continuous recovery timer
            self._recovery_focused_since = None
            return action

        if self._recovery_focused_since is None:
            self._recovery_focused_since = now
            return action

        held_for = now - self._recovery_focused_since
        if held_for < self.config.recovery_hold_s:
            return action

        # Prevent overlapping recovery checks or rapid spam after a failed check
        if self._pending_check_kind == "recovery":
            return action
        if (
            self._last_recovery_check_at is not None
            and (now - self._last_recovery_check_at) < self.config.recovery_retry_cooldown_s
        ):
            return action

        self._pending_check_kind = "recovery"
        self._last_recovery_check_at = now
        action.request_vlm_check = True
        action.check_kind = "recovery"
        return action

    def on_vlm_result(self, distracted: bool, reason: str = "") -> StateAction:
        """Process a Stage 2 Ollama vision judgement."""
        action = StateAction()
        if not self.is_monitoring_active:
            # Suppress stale in-flight VLM responses that arrive during Break/Pause/Idle
            self._pending_check_kind = None
            return action

        if reason:
            self.last_vlm_reason = reason

        check_kind = self._pending_check_kind
        self._pending_check_kind = None

        # --- Recovery check during active ALARM ---
        if self.alert_state == AlertState.ALARM or check_kind == "recovery":
            now = self._clock()
            still_focused_long_enough = (
                self._is_currently_focused_posture
                and self._recovery_focused_since is not None
                and (now - self._recovery_focused_since) >= self.config.recovery_hold_s
            )
            if not distracted and still_focused_long_enough:
                self.strikes = 0
                self.alert_state = AlertState.FOCUSED
                self._recovery_focused_since = None
                self._last_recovery_check_at = None
                self._warning_started_at = None
                action.stop_alarm = True
            else:
                # Remain in ALARM; if still distracted, restart recovery hold
                if distracted:
                    self._recovery_focused_since = None
            return action

        # --- Strike 2 confirmation check ---
        if check_kind == "strike2" or self.strikes >= 1:
            if distracted:
                self.strikes = 2
                self.alert_state = AlertState.ALARM
                self._warning_started_at = None
                self._recovery_focused_since = None
                self.stats.distractions_caught += 1
                self.stats.current_streak_seconds = 0.0
                action.start_alarm = True
                action.alarm_reason = reason or "Phone distraction detected"
            else:
                # False alarm on confirmation — reset cleanly to FOCUSED
                self.strikes = 0
                self.alert_state = AlertState.FOCUSED
                self._warning_started_at = None
            return action

        # --- Strike 1 check ---
        if distracted:
            self.strikes = 1
            self.alert_state = AlertState.WARNING
            self._warning_started_at = self._clock()
        else:
            self.strikes = 0
            self.alert_state = AlertState.FOCUSED
            self._warning_started_at = None

        return action

    def _reset_detection_tracking(self) -> None:
        self.strikes = 0
        self._pending_check_kind = None
        self._warning_started_at = None
        self._recovery_focused_since = None
        self._last_recovery_check_at = None
        self._is_currently_focused_posture = True
