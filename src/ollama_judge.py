"""Stage 2 Local Ollama Vision Judge (gemma4:e2b / installed gemma4 vision models).

Communicates strictly with the local Ollama server (http://localhost:11434).
Frames are resized to 384x384 and JPEG-encoded in memory only — never written to disk.
"""

from __future__ import annotations

import base64
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional
from urllib.parse import urlparse

import cv2
import numpy as np
import requests


DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "gemma4:e2b"
DEFAULT_KEEP_ALIVE = "2m"
DEFAULT_TIMEOUT_S = 8.0
VLM_IMAGE_SIZE = (384, 384)
VLM_JPEG_QUALITY = 80

# Vision model preference order when auto-detecting an installed fallback model
_VISION_MODEL_PRIORITY = (
    "gemma4:e2b",
    "llava",
    "qwen2.5vl",
    "llama3.2-vision",
    "minicpm-v",
    "gemma4:e4b",
    "gemma4",
)

SYSTEM_PROMPT = (
    "You are FocusSiren, a webcam smartphone-distraction classifier.\n"
    "Look closely at the person's hands, gaze, and objects in the image.\n\n"
    "RETURN {\"distracted\": true} IF:\n"
    "- The person is holding, looking at, texting on, or scrolling a smartphone/mobile phone "
    "(in one hand, two hands, held up, on the desk, or in their lap).\n"
    "- A glowing phone screen or rectangular smartphone is visible in hand/view, OR their hands and "
    "downward gaze clearly show phone-scrolling/texting posture.\n\n"
    "RETURN {\"distracted\": false} (EXPLICIT ALLOWLIST):\n"
    "- Holding a pen, pencil, or stylus; writing in a notebook or reading a paper textbook.\n"
    "- Using a calculator, keyboard, or mouse.\n"
    "- Drinking from a mug, cup, or water bottle.\n"
    "- Resting chin or head on hand while looking at the monitor/thinking.\n"
    "- Looking angled toward a side or vertical monitor (webcam may be mounted high/side).\n\n"
    "BIAS TOWARD INNOCENCE:\n"
    "- If the image is too blurry, dark, or genuinely ambiguous with no smartphone or "
    "phone-scrolling posture visible, return {\"distracted\": false}.\n\n"
    "Respond strictly with JSON only:\n"
    "{\"distracted\": true/false, \"reason\": \"short 5-word description\"}"
)

USER_PROMPT = (
    "Look carefully for a smartphone or phone-scrolling posture. "
    "Return JSON only: {\"distracted\": true/false, \"reason\": \"short 5-word description\"}"
)


@dataclass
class JudgeResult:
    distracted: bool
    reason: str
    latency_ms: float = 0.0
    error: Optional[str] = None


@dataclass
class OllamaHealth:
    reachable: bool
    model_available: bool
    available_models: list[str] = field(default_factory=list)
    recommended_model: Optional[str] = None
    message: str = ""


def pick_best_installed_vision_model(
    available_models: list[str], preferred: str = DEFAULT_MODEL
) -> Optional[str]:
    """Return preferred if installed, otherwise the best installed local vision model."""
    if not available_models:
        return None
    for name in available_models:
        if name == preferred or name == f"{preferred}:latest":
            return name
    for prefix in _VISION_MODEL_PRIORITY:
        for name in available_models:
            if name == prefix or name.startswith(prefix + ":") or name.startswith(prefix):
                return name
    return None


def _validate_localhost_url(url: str) -> str:
    parsed = urlparse(url.rstrip("/"))
    if parsed.scheme not in ("http", "https") or parsed.hostname not in (
        "localhost",
        "127.0.0.1",
        "::1",
    ):
        raise ValueError(
            f"FocusSiren is 100% local and only permits localhost Ollama URLs; got {url!r}"
        )
    return url.rstrip("/")


def _enhance_low_light(frame: np.ndarray) -> np.ndarray:
    """Brighten dim webcam frames in memory (adaptive gamma + mild CLAHE) for VLM clarity."""
    mean_luma = float(np.mean(frame))
    if mean_luma >= 85.0 or mean_luma <= 1.0:
        return frame

    gamma = max(0.45, min(0.75, mean_luma / 110.0))
    lut = np.array(
        [int(round(((i / 255.0) ** gamma) * 255.0)) for i in range(256)],
        dtype=np.uint8,
    )
    lifted = cv2.LUT(frame.astype(np.uint8, copy=False), lut)

    if lifted.ndim == 3 and lifted.shape[2] == 3:
        lab = cv2.cvtColor(lifted, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_chan = clahe.apply(l_chan)
        return cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
    return lifted


def encode_frame_for_vlm(frame: np.ndarray) -> str:
    """Resize BGR/RGB OpenCV frame in memory to 384x384 and JPEG-encode (q=80) to base64."""
    if frame is None or frame.size == 0:
        raise ValueError("Cannot encode empty frame")
    enhanced = _enhance_low_light(frame)
    resized = cv2.resize(enhanced, VLM_IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(
        ".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), VLM_JPEG_QUALITY]
    )
    if not ok:
        raise RuntimeError("Failed to JPEG-encode frame in memory")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def parse_judge_response(raw_text: str) -> tuple[bool, str]:
    """Safely parse strict JSON from VLM output, defaulting to distracted=False on error."""
    if not raw_text or not isinstance(raw_text, str):
        return False, "Empty model response"

    cleaned = raw_text.strip()

    fence_match = re.search(
        r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE
    )
    if fence_match:
        cleaned = fence_match.group(1).strip()
    elif not cleaned.startswith("{"):
        brace_match = re.search(r"\{.*?\}", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0).strip()

    try:
        data = json.loads(cleaned)
    except (json.JSONDecodeError, TypeError, ValueError):
        return False, "Unparseable model JSON"

    if not isinstance(data, dict):
        return False, "Invalid JSON structure"

    raw_distracted = data.get("distracted", False)
    if isinstance(raw_distracted, bool):
        distracted = raw_distracted
    elif isinstance(raw_distracted, str):
        distracted = raw_distracted.strip().lower() == "true"
    else:
        distracted = False

    raw_reason = data.get("reason", "")
    reason = str(raw_reason).strip() if raw_reason is not None else ""
    if not reason:
        reason = "Phone distraction" if distracted else "Focused on task"
    if len(reason) > 80:
        reason = reason[:77].rstrip() + "..."

    return distracted, reason


class OllamaJudge:
    """Local Ollama HTTP client for on-demand vision distraction checks."""

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_URL,
        model: str = DEFAULT_MODEL,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        cold_start_timeout_s: Optional[float] = None,
        auto_fallback_on_404: bool = False,
        keep_alive: str = DEFAULT_KEEP_ALIVE,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.base_url: str = _validate_localhost_url(base_url)
        self.model: str = model
        self.timeout_s: float = timeout_s
        self.cold_start_timeout_s: Optional[float] = cold_start_timeout_s
        self.auto_fallback_on_404: bool = auto_fallback_on_404
        self.keep_alive: str = keep_alive
        self._session: requests.Session = session or requests.Session()
        self._model_warm: bool = False

    def set_model(self, model: str) -> None:
        if model != self.model:
            self.model = model
            self._model_warm = False

    def build_chat_payload(self, image_b64: str) -> dict[str, Any]:
        """Build the exact Ollama /api/chat request payload."""
        return {
            "model": self.model,
            "stream": False,
            "think": False,
            "format": "json",
            "keep_alive": self.keep_alive,
            "options": {
                "num_ctx": 2048,
                "temperature": 0.0,
            },
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": USER_PROMPT,
                    "images": [image_b64],
                },
            ],
        }

    def check_health(self, timeout_s: float = 3.0) -> OllamaHealth:
        """Ping /api/tags to verify Ollama is running and the configured model exists."""
        url = f"{self.base_url}/api/tags"
        try:
            resp = self._session.get(url, timeout=timeout_s)
            resp.raise_for_status()
            payload = resp.json()
        except requests.RequestException as exc:
            return OllamaHealth(
                reachable=False,
                model_available=False,
                message=f"Ollama offline at {self.base_url} ({exc.__class__.__name__})",
            )
        except ValueError:
            return OllamaHealth(
                reachable=True,
                model_available=False,
                message="Ollama returned invalid /api/tags JSON",
            )

        models_raw = payload.get("models", []) if isinstance(payload, dict) else []
        names = [
            str(m.get("name", ""))
            for m in models_raw
            if isinstance(m, dict) and m.get("name")
        ]

        target = self.model.strip()
        found = any(
            name == target or name == f"{target}:latest" or name.split(":")[0] == target
            for name in names
        )
        recommended = pick_best_installed_vision_model(names, preferred=target)
        if found:
            return OllamaHealth(
                reachable=True,
                model_available=True,
                available_models=names,
                recommended_model=target,
                message=f"Ollama ready ({self.model})",
            )

        return OllamaHealth(
            reachable=True,
            model_available=False,
            available_models=names,
            recommended_model=recommended,
            message=f"Model '{self.model}' not found. Run: ollama pull {self.model}",
        )

    def judge_frame(self, frame: np.ndarray) -> JudgeResult:
        """Encode frame in memory and query local Ollama /api/chat with strict timeout."""
        t0 = time.perf_counter()
        try:
            image_b64 = encode_frame_for_vlm(frame)
        except Exception as exc:
            return JudgeResult(
                distracted=False,
                reason="Frame encoding skipped",
                latency_ms=0.0,
                error=str(exc),
            )

        return self.judge_base64(image_b64, start_time=t0)

    def judge_base64(
        self, image_b64: str, start_time: Optional[float] = None
    ) -> JudgeResult:
        """Send an already-encoded 384x384 JPEG base64 frame to Ollama /api/chat."""
        t0 = start_time if start_time is not None else time.perf_counter()
        url = f"{self.base_url}/api/chat"
        payload = self.build_chat_payload(image_b64)
        effective_timeout = (
            self.cold_start_timeout_s
            if (not self._model_warm and self.cold_start_timeout_s is not None)
            else self.timeout_s
        )

        try:
            resp = self._session.post(url, json=payload, timeout=effective_timeout)
            if getattr(resp, "status_code", 200) == 404 and self.auto_fallback_on_404:
                health = self.check_health(timeout_s=2.0)
                if health.recommended_model and health.recommended_model != self.model:
                    self.set_model(health.recommended_model)
                    payload = self.build_chat_payload(image_b64)
                    resp = self._session.post(
                        url, json=payload, timeout=effective_timeout
                    )
            resp.raise_for_status()
            data = resp.json()
        except requests.Timeout:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return JudgeResult(
                distracted=False,
                reason="Ollama request timed out",
                latency_ms=latency_ms,
                error="timeout",
            )
        except requests.HTTPError as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            status = getattr(exc.response, "status_code", None)
            if status == 404:
                return JudgeResult(
                    distracted=False,
                    reason=f"Model '{self.model}' not installed",
                    latency_ms=latency_ms,
                    error="model_not_found",
                )
            return JudgeResult(
                distracted=False,
                reason=f"Ollama HTTP {status or 'error'}",
                latency_ms=latency_ms,
                error=str(exc),
            )
        except requests.RequestException as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return JudgeResult(
                distracted=False,
                reason="Ollama connection failed",
                latency_ms=latency_ms,
                error=str(exc),
            )
        except ValueError as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return JudgeResult(
                distracted=False,
                reason="Invalid HTTP JSON body",
                latency_ms=latency_ms,
                error=str(exc),
            )

        self._model_warm = True
        latency_ms = (time.perf_counter() - t0) * 1000.0
        content = ""
        prompt_eval_count = None
        if isinstance(data, dict):
            prompt_eval_count = data.get("prompt_eval_count")
            msg = data.get("message")
            if isinstance(msg, dict):
                content = str(msg.get("content", ""))
            elif "response" in data:
                content = str(data.get("response", ""))

        lower_content = content.lower()
        if (
            isinstance(prompt_eval_count, int)
            and prompt_eval_count < 150
            and ("provide an image" in lower_content or "upload the image" in lower_content)
        ):
            return JudgeResult(
                distracted=False,
                reason=f"Model '{self.model}' ignored image",
                latency_ms=latency_ms,
                error="vision_not_processed",
            )

        distracted, reason = parse_judge_response(content)
        return JudgeResult(
            distracted=distracted,
            reason=reason,
            latency_ms=latency_ms,
            error=None,
        )

    def unload_model(self, timeout_s: float = 5.0) -> bool:
        """Immediately unload the model from GPU VRAM by sending keep_alive=0."""
        self._model_warm = False
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "keep_alive": 0,
        }
        try:
            resp = self._session.post(url, json=payload, timeout=timeout_s)
            resp.raise_for_status()
            return True
        except requests.RequestException:
            return False
