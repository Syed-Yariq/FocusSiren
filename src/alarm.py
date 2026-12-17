"""Alarm audio engine (pygame.mixer), programmatic siren generator, and offline TTS."""

from __future__ import annotations

import os
import queue
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Optional

import numpy as np


DEFAULT_SIREN_FILENAME = "default_siren.wav"
ESCALATION_DURATION_S = 15.0
ESCALATION_START_RATIO = 0.5


def get_app_data_dir() -> Path:
    """Return a writable directory for runtime-generated assets (source or frozen .exe)."""
    candidates: list[Path] = []
    if not getattr(sys, "frozen", False):
        candidates.append(Path(__file__).resolve().parent.parent / "assets")
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        candidates.append(Path(local_app) / "FocusSiren")
    candidates.append(Path(tempfile.gettempdir()) / "FocusSiren")

    for path in candidates:
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe = path / ".write_probe"
            probe.write_bytes(b"")
            probe.unlink(missing_ok=True)
            return path
        except OSError:
            continue

    return Path(tempfile.gettempdir())


def generate_default_siren(
    output_path: str | Path,
    duration_s: float = 2.0,
    sample_rate: int = 44100,
) -> Path:
    """Synthesize a loud, unmistakable dual-tone sweeping siren WAV using numpy + wave."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    num_samples = int(duration_s * sample_rate)
    t = np.linspace(0.0, duration_s, num_samples, endpoint=False, dtype=np.float64)

    # Sweeping emergency/klaxon dual-tone waveform (680 Hz <-> 1220 Hz, 2 sweeps per loop)
    sweep_hz = 1.0  # 1 full cycle per second -> seamless 2s loop
    lfo = 0.5 * (1.0 - np.cos(2.0 * np.pi * sweep_hz * t))
    inst_freq = 680.0 + 540.0 * lfo
    phase = 2.0 * np.pi * np.cumsum(inst_freq) / sample_rate

    # Fundamental + biting 3rd harmonic for unmistakable presence
    signal = 0.72 * np.sin(phase) + 0.23 * np.sin(3.0 * phase) + 0.05 * np.sin(5.0 * phase)
    # Soft clip for loud, punchy siren without harsh digital wraparound
    signal = np.tanh(signal * 1.4)

    # Subtle 5ms fade at ends for seamless looping without clicks
    fade_samples = min(int(0.005 * sample_rate), num_samples // 10)
    if fade_samples > 0:
        fade = np.linspace(0.0, 1.0, fade_samples)
        signal[:fade_samples] *= fade
        signal[-fade_samples:] *= fade[::-1]

    pcm16 = np.int16(np.clip(signal, -1.0, 1.0) * 32767)

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit PCM
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())

    return path


class _TTSWorker:
    """Dedicated background worker for offline pyttsx3 reprimands."""

    def __init__(self) -> None:
        self._queue: queue.Queue[Optional[str]] = queue.Queue()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="FocusSirenTTS", daemon=True)
        self._thread.start()

    def speak(self, text: str) -> None:
        if not text:
            return
        self.start()
        # Keep only the freshest reprimand in queue
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._queue.put(text)

    def clear_pending(self) -> None:
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def shutdown(self) -> None:
        self._stop_event.set()
        self.clear_pending()
        self._queue.put(None)
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)

    def _run(self) -> None:
        engine = None
        try:
            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", 175)
            engine.setProperty("volume", 1.0)
        except Exception:
            engine = None

        while not self._stop_event.is_set():
            try:
                text = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if text is None or self._stop_event.is_set():
                break
            if engine is not None:
                try:
                    engine.say(text)
                    engine.runAndWait()
                except Exception:
                    pass


class AlarmEngine:
    """Looping alarm player with escalating volume, custom audio, and optional TTS."""

    def __init__(
        self,
        default_siren_path: Optional[str | Path] = None,
        volume: float = 0.85,
        escalating_volume: bool = True,
        tts_enabled: bool = False,
        enable_audio: bool = True,
    ) -> None:
        if default_siren_path is None:
            default_siren_path = get_app_data_dir() / DEFAULT_SIREN_FILENAME
        self.default_siren_path = Path(default_siren_path)
        self.custom_audio_path: Optional[Path] = None

        self._base_volume: float = float(np.clip(volume, 0.0, 1.0))
        self.escalating_volume: bool = escalating_volume
        self.tts_enabled: bool = tts_enabled

        self._active: bool = False
        self._started_at: float = 0.0
        self._last_tts_at: float = 0.0
        self._current_reason: str = ""

        self._mixer_ready: bool = False
        self._pygame = None
        self._tts = _TTSWorker()
        self._escalation_stop = threading.Event()
        self._escalation_thread: Optional[threading.Thread] = None

        self.ensure_default_siren()
        if enable_audio:
            self._init_mixer()

    def ensure_default_siren(self) -> Path:
        """Generate the synthetic siren WAV on first run if missing."""
        if not self.default_siren_path.is_file() or self.default_siren_path.stat().st_size == 0:
            generate_default_siren(self.default_siren_path)
        return self.default_siren_path

    def _init_mixer(self) -> None:
        try:
            import pygame

            self._pygame = pygame
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=1024)
            self._mixer_ready = True
        except Exception:
            self._mixer_ready = False

    @property
    def is_playing(self) -> bool:
        return self._active

    @property
    def active_audio_path(self) -> Path:
        if self.custom_audio_path and self.custom_audio_path.is_file():
            return self.custom_audio_path
        return self.ensure_default_siren()

    @property
    def volume(self) -> float:
        return self._base_volume

    def set_volume(self, volume: float) -> None:
        self._base_volume = float(np.clip(volume, 0.0, 1.0))
        if self._active and self._mixer_ready and self._pygame is not None:
            self._apply_current_volume()

    def set_custom_audio(self, path: Optional[str | Path]) -> bool:
        if not path:
            self.custom_audio_path = None
            return True
        candidate = Path(path)
        if candidate.is_file() and candidate.suffix.lower() in (".wav", ".mp3", ".ogg"):
            self.custom_audio_path = candidate
            return True
        return False

    def compute_effective_volume(self, elapsed_s: float) -> float:
        """Compute current playback volume (ramps 50% -> 100% of max if escalating)."""
        if not self.escalating_volume:
            return self._base_volume
        progress = min(max(elapsed_s / ESCALATION_DURATION_S, 0.0), 1.0)
        # Ramp from 50% (0.5) up to 100% (1.0), scaled by user's base volume slider
        # (and guaranteed to reach full 1.0 when slider is maxed, or base_volume * ramp)
        ratio = ESCALATION_START_RATIO + (1.0 - ESCALATION_START_RATIO) * progress
        return float(np.clip(self._base_volume * ratio, 0.0, 1.0))

    def _apply_current_volume(self) -> None:
        if not self._mixer_ready or self._pygame is None:
            return
        elapsed = max(0.0, time.monotonic() - self._started_at)
        vol = self.compute_effective_volume(elapsed)
        try:
            self._pygame.mixer.music.set_volume(vol)
        except Exception:
            pass

    def start(self, reason: str = "") -> None:
        """Start looping the alarm audio (and optional TTS reprimand)."""
        self._current_reason = reason.strip()
        if self._active:
            return

        self._active = True
        self._started_at = time.monotonic()
        self._last_tts_at = 0.0

        audio_path = self.active_audio_path
        if self._mixer_ready and self._pygame is not None:
            try:
                self._pygame.mixer.music.load(str(audio_path))
                self._apply_current_volume()
                self._pygame.mixer.music.play(loops=-1)
            except Exception:
                # Fallback to default siren if custom file failed to decode
                if audio_path != self.default_siren_path:
                    try:
                        fallback = self.ensure_default_siren()
                        self._pygame.mixer.music.load(str(fallback))
                        self._apply_current_volume()
                        self._pygame.mixer.music.play(loops=-1)
                    except Exception:
                        pass

        if self.tts_enabled:
            self._speak_reprimand()

        # Start lightweight escalation / repeat-TTS updater thread
        self._escalation_stop.clear()
        self._escalation_thread = threading.Thread(
            target=self._alarm_maintenance_loop,
            name="FocusSirenAlarmLoop",
            daemon=True,
        )
        self._escalation_thread.start()

    def _speak_reprimand(self) -> None:
        self._last_tts_at = time.monotonic()
        if self._current_reason:
            phrase = f"Put the phone down! {self._current_reason}. Get back to work!"
        else:
            phrase = "Put the phone down! Get back on task!"
        self._tts.speak(phrase)

    def _alarm_maintenance_loop(self) -> None:
        while not self._escalation_stop.wait(timeout=0.4):
            if not self._active:
                break
            if self.escalating_volume:
                self._apply_current_volume()
            if self.tts_enabled and (time.monotonic() - self._last_tts_at) >= 6.0:
                self._speak_reprimand()

    def stop(self) -> None:
        """Immediately stop looping audio and clear pending TTS."""
        self._active = False
        self._escalation_stop.set()
        self._tts.clear_pending()
        if self._mixer_ready and self._pygame is not None:
            try:
                self._pygame.mixer.music.stop()
            except Exception:
                pass

    def shutdown(self) -> None:
        """Cleanly release mixer and TTS worker on application exit."""
        self.stop()
        self._tts.shutdown()
        if self._mixer_ready and self._pygame is not None:
            try:
                self._pygame.mixer.quit()
            except Exception:
                pass
            self._mixer_ready = False
