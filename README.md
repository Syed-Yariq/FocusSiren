# FocusSiren

> [!WARNING]
> **Status: Not Properly Working Yet (WIP)** — Live end-to-end phone distraction detection is currently incomplete/under investigation (requires a newer Ollama version than `0.30.7` for `gemma4:e2b` vision support and further real-world calibration). Paused for now.

**FocusSiren** is a 100% local, privacy-first, low-RAM Windows 11 desktop application that pairs a customizable Pomodoro timer with a two-stage AI webcam distraction detector (**MediaPipe Face Landmarker** gatekeeper + local **Ollama `gemma4:e2b`** vision judge). If you pick up your phone or doomscroll during a Focus session, FocusSiren confirms it with a 2-strike anti-false-positive check and sounds an alarm until you get back on task.

---

## Key Features

- **100% Local & Offline Privacy:**
  - Talks exclusively to `http://localhost:11434`. Never makes external network calls at runtime.
  - Webcam frames are resized (`384x384`, JPEG quality 80) strictly in RAM — never saved to disk.
  - Webcam is immediately released (`cv2.VideoCapture.release()`) during Breaks, Pause, Stop, and Exit.
- **Two-Stage Zero-False-Positive Architecture:**
  - **Stage 1 — MediaPipe Gatekeeper (CPU-only, ~3 FPS):** Tracks head pitch (looking down), yaw (looking away), and face presence. Never triggers the alarm on its own; flags suspicious posture only after `>= 1.5s` continuously, plus a configurable periodic fallback timer (default `10s`) to catch upright phone use.
  - **Stage 2 — Local Ollama `gemma4:e2b` Vision Judge (On-Demand):** Invoked only when Stage 1 flags suspicious posture, on fallback intervals, or during alarm recovery verification. Uses `num_ctx: 2048`, `temperature: 0.0`, `think: false`, `format: "json"`, and `keep_alive: "2m"` with an explicit study-tool allowlist (pen/pencil, notebook/textbook, calculator/keyboard/mouse, mug/water bottle, resting chin on hand) and bias toward innocence.
  - **Explicit VRAM Management:** Automatically sends `keep_alive: 0` to Ollama whenever entering Short Break, Long Break, Paused, Stopped, or Exit (plus a manual **Unload Model from VRAM** button in the footer) so 8 GB GPUs (e.g. RX 6600 XT) stay free.
- **2-Strike Confirmation & Hysteresis:**
  - Strike 1 enters a silent `WARNING` badge, waits `2.0s` (configurable), captures a fresh frame, and re-queries Ollama.
  - Strike 2 triggers `ALARM`; a `false` second check resets cleanly to `FOCUSED`.
  - Recovery requires continuous focused posture (`>= 1.5s`) **and** Ollama confirmation (`distracted: false`).
- **Alarm & Shouting Audio Engine:**
  - Automatically synthesizes a loud dual-tone sweeping siren `.wav` on first run (`numpy` + `wave`) — zero external assets required.
  - Custom `.wav`/`.mp3` alarm support, volume slider, toggleable **Escalating Volume** (`50% -> 100%`), and optional offline `pyttsx3` TTS reprimand.
- **Minimalist Dark-Mode PyQt6 UI:**
  - Clean charcoal UI with large countdown timer, live status pill (`FOCUSED`, `CHECKING`, `WARNING`, `ALARM`, `BREAK`), last VLM reason, toggleable webcam preview (hidden by default), session summary stats, and live RAM (`psutil`) + Ollama latency footer.

---

## Prerequisites

1. **Windows 11** & **Python 3.10+** (verified on Python 3.14).
2. **Ollama** installed locally from [ollama.com](https://ollama.com).
3. Pull the vision model once:

```powershell
ollama pull gemma4:e2b
```

---

## Setup & Run From Source

```powershell
# 1. Create and activate an isolated virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install lightweight dependencies (no PyTorch/TensorFlow/Ultralytics)
pip install -r requirements.txt

# 3. Launch FocusSiren
python main.py
```

On launch, FocusSiren automatically checks `http://localhost:11434` (silently starting `ollama serve` if Ollama is installed but not yet running) and verifies `gemma4:e2b` is available.

---

## Standalone Windows Executable (`.exe`)

FocusSiren includes `build_exe.py` to build a single-file `dist\FocusSiren.exe` with the MediaPipe `face_landmarker.task` model bundled inside:

```powershell
.\.venv\Scripts\pip.exe install pyinstaller
.\.venv\Scripts\python.exe build_exe.py
```

Double-clicking `dist\FocusSiren.exe` automatically starts `ollama serve` in the background if needed, checks `gemma4:e2b` (offering a one-click **Pull Model** button if not pulled yet), and opens the FocusSiren desktop app.

---

## Running Tests

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
.\.venv\Scripts\pytest.exe -v
```

---

## Project Structure

```text
FocusSiren/
├── main.py                    # Entry point & clean shutdown hooks
├── build_exe.py               # Standalone Windows .exe builder (PyInstaller)
├── requirements.txt           # Lightweight Python dependencies
├── pytest.ini                 # Pytest configuration
├── assets/
│   └── face_landmarker.task   # Bundled MediaPipe Face Landmarker model
├── src/
│   ├── gatekeeper.py          # Stage 1: QThread OpenCV + MediaPipe (~3 FPS)
│   ├── ollama_judge.py        # Stage 2: Local Ollama 384x384 vision client
│   ├── ollama_bootstrap.py    # Silent `ollama serve` auto-starter
│   ├── state_machine.py       # Pomodoro timer, 2-strike & hysteresis logic
│   ├── alarm.py               # Synthetic siren, pygame mixer & pyttsx3 TTS
│   └── ui.py                  # Minimalist dark-mode PyQt6 UI
└── tests/
    ├── test_state_machine.py  # Pomodoro, 2-strike, hysteresis & suppression tests
    ├── test_ollama_judge.py   # Payload, keep_alive=0, JSON & timeout tests
    └── test_smoke.py          # Synthetic siren WAV & headless PyQt6 smoke tests
```
