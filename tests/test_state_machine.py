"""Unit tests for FocusStateMachine (Pomodoro, 2-strike confirmation, hysteresis)."""

from __future__ import annotations

import pytest

from src.state_machine import (
    AlertState,
    FocusStateMachine,
    PomodoroPhase,
    TimerConfig,
)


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_pomodoro_transitions_focus_short_break_long_break() -> None:
    clock = FakeClock()
    cfg = TimerConfig(
        focus_minutes=1,
        short_break_minutes=1,
        long_break_minutes=2,
        cycles_before_long_break=2,
    )
    sm = FocusStateMachine(config=cfg, clock=clock)

    assert sm.phase == PomodoroPhase.IDLE
    assert sm.alert_state == AlertState.IDLE

    # Start -> FOCUS (Cycle 1)
    act = sm.start()
    assert sm.phase == PomodoroPhase.FOCUS
    assert sm.alert_state == AlertState.FOCUSED
    assert act.start_monitoring is True

    # Expire Cycle 1 Focus -> SHORT_BREAK
    act = sm.tick(60.0)
    assert sm.phase == PomodoroPhase.SHORT_BREAK
    assert sm.alert_state == AlertState.BREAK
    assert sm.stats.completed_focus_cycles == 1
    assert act.stop_monitoring is True
    assert act.unload_vram is True

    # Expire SHORT_BREAK -> FOCUS (Cycle 2)
    act = sm.tick(60.0)
    assert sm.phase == PomodoroPhase.FOCUS
    assert sm.alert_state == AlertState.FOCUSED
    assert act.start_monitoring is True

    # Expire Cycle 2 Focus -> LONG_BREAK (since cycles_before_long_break == 2)
    act = sm.tick(60.0)
    assert sm.phase == PomodoroPhase.LONG_BREAK
    assert sm.alert_state == AlertState.BREAK
    assert sm.remaining_seconds == pytest.approx(120.0)
    assert sm.stats.completed_focus_cycles == 2
    assert act.stop_monitoring is True
    assert act.unload_vram is True

    # Skip LONG_BREAK -> back to FOCUS
    act = sm.skip_phase()
    assert sm.phase == PomodoroPhase.FOCUS
    assert sm.alert_state == AlertState.FOCUSED
    assert act.start_monitoring is True


def test_two_strike_confirmation_triggers_alarm_only_on_second_strike() -> None:
    clock = FakeClock()
    cfg = TimerConfig(focus_minutes=25, confirm_delay_s=2.0)
    sm = FocusStateMachine(config=cfg, clock=clock)
    sm.start()

    # Stage 1 flags suspicious posture -> requests Strike 1 VLM check
    act = sm.on_suspicious_posture()
    assert act.request_vlm_check is True
    assert act.check_kind == "strike1"
    assert sm.alert_state == AlertState.CHECKING

    # Strike 1 returns distracted=True -> WARNING (NO alarm yet)
    act = sm.on_vlm_result(True, "Holding smartphone")
    assert sm.strikes == 1
    assert sm.alert_state == AlertState.WARNING
    assert act.start_alarm is False
    assert sm.stats.distractions_caught == 0

    # Before 2.0s elapsed -> still waiting in WARNING
    clock.advance(1.5)
    act = sm.tick(1.5)
    assert act.request_vlm_check is False
    assert sm.alert_state == AlertState.WARNING

    # After 2.0s elapsed -> requests Strike 2 confirmation
    clock.advance(0.6)
    act = sm.tick(0.6)
    assert act.request_vlm_check is True
    assert act.check_kind == "strike2"
    assert sm.alert_state == AlertState.CHECKING

    # Strike 2 returns distracted=True -> ALARM immediately
    act = sm.on_vlm_result(True, "Scrolling smartphone")
    assert sm.strikes == 2
    assert sm.alert_state == AlertState.ALARM
    assert act.start_alarm is True
    assert act.alarm_reason == "Scrolling smartphone"
    assert sm.stats.distractions_caught == 1
    assert sm.stats.current_streak_seconds == 0.0


def test_false_check_on_strike_two_resets_to_focused() -> None:
    clock = FakeClock()
    cfg = TimerConfig(focus_minutes=25, confirm_delay_s=2.0)
    sm = FocusStateMachine(config=cfg, clock=clock)
    sm.start()

    # Strike 1
    sm.on_suspicious_posture()
    act1 = sm.on_vlm_result(True, "Looking down")
    assert sm.alert_state == AlertState.WARNING
    assert sm.strikes == 1
    assert act1.start_alarm is False

    # Wait 2.0s for Strike 2 check
    clock.advance(2.1)
    act2 = sm.tick(2.1)
    assert act2.request_vlm_check is True
    assert act2.check_kind == "strike2"

    # Strike 2 returns distracted=False -> resets cleanly to FOCUSED
    act3 = sm.on_vlm_result(False, "Writing in notebook")
    assert sm.strikes == 0
    assert sm.alert_state == AlertState.FOCUSED
    assert act3.start_alarm is False
    assert sm.stats.distractions_caught == 0


def test_hysteresis_recovery_requires_continuous_focus_and_vlm_clear() -> None:
    clock = FakeClock()
    cfg = TimerConfig(
        focus_minutes=25,
        confirm_delay_s=2.0,
        recovery_hold_s=1.5,
        recovery_retry_cooldown_s=2.0,
    )
    sm = FocusStateMachine(config=cfg, clock=clock)
    sm.start()

    # Drive to ALARM via 2 strikes
    sm.on_suspicious_posture()
    sm.on_vlm_result(True, "Phone visible")
    clock.advance(2.0)
    sm.tick(2.0)
    alarm_act = sm.on_vlm_result(True, "Phone visible")
    assert alarm_act.start_alarm is True
    assert sm.alert_state == AlertState.ALARM

    # User looks back at screen for 1.0s (< 1.5s) -> no recovery check yet
    act = sm.on_posture_update(is_focused=True)
    assert act.request_vlm_check is False
    clock.advance(1.0)
    act = sm.on_posture_update(is_focused=True)
    assert act.request_vlm_check is False

    # User looks away again -> breaks continuous hold!
    clock.advance(0.2)
    sm.on_posture_update(is_focused=False)

    # Starts looking back again: 1.0s is still not enough because timer reset
    clock.advance(0.2)
    sm.on_posture_update(is_focused=True)
    clock.advance(1.0)
    act = sm.on_posture_update(is_focused=True)
    assert act.request_vlm_check is False

    # Hold reaches >= 1.5s continuously -> requests recovery VLM check
    clock.advance(0.6)
    act = sm.on_posture_update(is_focused=True)
    assert act.request_vlm_check is True
    assert act.check_kind == "recovery"
    assert sm.alert_state == AlertState.ALARM  # Still blaring until VLM confirms

    # Suppose VLM says still distracted -> alarm stays active
    act = sm.on_vlm_result(True, "Still holding phone")
    assert act.stop_alarm is False
    assert sm.alert_state == AlertState.ALARM

    # Hold focused again for >= 1.5s after retry cooldown -> recovery check
    clock.advance(2.1)
    sm.on_posture_update(is_focused=True)
    clock.advance(1.6)
    act = sm.on_posture_update(is_focused=True)
    assert act.request_vlm_check is True
    assert act.check_kind == "recovery"

    # VLM confirms distracted=False while still focused -> ALARM clears!
    act = sm.on_vlm_result(False, "Focused on monitor")
    assert act.stop_alarm is True
    assert sm.alert_state == AlertState.FOCUSED
    assert sm.strikes == 0


def test_detection_suppressed_and_vram_unloaded_during_pause_and_break() -> None:
    clock = FakeClock()
    sm = FocusStateMachine(config=TimerConfig(focus_minutes=25), clock=clock)
    sm.start()

    # Trigger active ALARM first
    sm.on_suspicious_posture()
    sm.on_vlm_result(True, "Phone")
    clock.advance(2.0)
    sm.tick(2.0)
    sm.on_vlm_result(True, "Phone")
    assert sm.alert_state == AlertState.ALARM

    # Pause immediately stops alarm, stops monitoring, unloads VRAM
    pause_act = sm.pause()
    assert sm.is_paused is True
    assert sm.alert_state == AlertState.PAUSED
    assert pause_act.stop_alarm is True
    assert pause_act.stop_monitoring is True
    assert pause_act.unload_vram is True

    # All detection events suppressed while paused
    assert sm.on_suspicious_posture().request_vlm_check is False
    assert sm.on_fallback_check().request_vlm_check is False
    assert sm.on_vlm_result(True, "Late response").start_alarm is False
    assert sm.alert_state == AlertState.PAUSED

    # Resume then skip into SHORT_BREAK -> detection suppressed & VRAM unloaded
    sm.start()
    brk_act = sm.skip_phase()
    assert sm.phase == PomodoroPhase.SHORT_BREAK
    assert sm.alert_state == AlertState.BREAK
    assert brk_act.stop_monitoring is True
    assert brk_act.unload_vram is True

    assert sm.on_suspicious_posture().request_vlm_check is False
    assert sm.on_fallback_check().request_vlm_check is False
    assert sm.on_vlm_result(True, "Phone during break").start_alarm is False
    assert sm.alert_state == AlertState.BREAK
