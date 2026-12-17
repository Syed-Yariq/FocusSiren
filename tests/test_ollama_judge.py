"""Unit tests for Stage 2 OllamaJudge client, payload verification, and safe parsing."""

from __future__ import annotations

import base64
from typing import Any
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
import requests

from src.ollama_judge import (
    DEFAULT_MODEL,
    SYSTEM_PROMPT,
    OllamaJudge,
    encode_frame_for_vlm,
    parse_judge_response,
    pick_best_installed_vision_model,
)


def _make_dummy_frame(h: int = 480, w: int = 640) -> np.ndarray:
    return np.full((h, w, 3), 128, dtype=np.uint8)


def _mock_response(json_data: dict[str, Any], status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_data
    resp.raise_for_status.return_value = None
    return resp


def test_encode_frame_resizes_to_384x384_jpeg_in_memory() -> None:
    frame = _make_dummy_frame(480, 640)
    b64 = encode_frame_for_vlm(frame)
    raw_bytes = base64.b64decode(b64)

    # JPEG magic bytes
    assert raw_bytes[:2] == b"\xff\xd8"
    decoded = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape[:2] == (384, 384)


def test_chat_request_payload_matches_exact_constraints() -> None:
    session = MagicMock(spec=requests.Session)
    session.post.return_value = _mock_response(
        {"message": {"content": '{"distracted": true, "reason": "Holding smartphone"}'}}
    )

    judge = OllamaJudge(session=session)
    res = judge.judge_frame(_make_dummy_frame())

    assert res.distracted is True
    assert res.reason == "Holding smartphone"
    assert res.error is None

    session.post.assert_called_once()
    call_args, call_kwargs = session.post.call_args
    assert call_args[0] == "http://localhost:11434/api/chat"
    assert call_kwargs["timeout"] == 8.0

    payload = call_kwargs["json"]
    assert payload["model"] == DEFAULT_MODEL == "gemma4:e2b"
    assert payload["stream"] is False
    assert payload["think"] is False
    assert payload["format"] == "json"
    assert payload["keep_alive"] == "2m"
    assert payload["options"] == {"num_ctx": 2048, "temperature": 0.0}

    # Verify system prompt allowlist & bias toward innocence
    sys_msg = payload["messages"][0]["content"]
    assert sys_msg == SYSTEM_PROMPT
    assert "notebook" in sys_msg.lower()
    assert "pen" in sys_msg.lower()
    assert "mug" in sys_msg.lower()
    assert "calculator" in sys_msg.lower()
    assert "ambiguous" in sys_msg.lower()
    assert len(payload["messages"][1]["images"]) == 1


def test_unload_model_sends_keep_alive_zero() -> None:
    session = MagicMock(spec=requests.Session)
    session.post.return_value = _mock_response({"done": True})

    judge = OllamaJudge(model="gemma4:e2b", session=session)
    ok = judge.unload_model()

    assert ok is True
    session.post.assert_called_once()
    call_args, call_kwargs = session.post.call_args
    assert call_args[0] == "http://localhost:11434/api/chat"
    assert call_kwargs["json"] == {"model": "gemma4:e2b", "keep_alive": 0}


def test_parse_judge_response_handles_markdown_fences_and_malformed_json() -> None:
    # Markdown fenced JSON
    distracted, reason = parse_judge_response(
        '```json\n{"distracted": true, "reason": "Scrolling phone in hand"}\n```'
    )
    assert distracted is True
    assert reason == "Scrolling phone in hand"

    # JSON surrounded by stray text
    distracted, reason = parse_judge_response(
        'Result: {"distracted": false, "reason": "Writing with pencil"}'
    )
    assert distracted is False
    assert reason == "Writing with pencil"

    # Malformed / truncated JSON -> ALWAYS defaults to distracted=False
    distracted, _ = parse_judge_response('{"distracted": true, "reason": "cut off...')
    assert distracted is False

    # Empty / non-JSON text -> ALWAYS defaults to distracted=False
    distracted, _ = parse_judge_response("not valid json at all")
    assert distracted is False

    # String "false" must NOT be treated as truthy bool
    distracted, _ = parse_judge_response('{"distracted": "false", "reason": "Safe"}')
    assert distracted is False


def test_judge_handles_timeout_and_connection_errors_safely() -> None:
    session = MagicMock(spec=requests.Session)
    session.post.side_effect = requests.Timeout("timed out")

    judge = OllamaJudge(session=session)
    res = judge.judge_frame(_make_dummy_frame())
    assert res.distracted is False
    assert res.error == "timeout"

    session.post.side_effect = requests.ConnectionError("refused")
    res2 = judge.judge_frame(_make_dummy_frame())
    assert res2.distracted is False
    assert res2.error is not None


def test_health_check_and_localhost_restriction() -> None:
    # Reject external network hosts
    with pytest.raises(ValueError):
        OllamaJudge(base_url="https://example.com")

    session = MagicMock(spec=requests.Session)
    session.get.return_value = _mock_response(
        {"models": [{"name": "gemma4:e2b"}, {"name": "llama3:latest"}]}
    )
    judge = OllamaJudge(session=session)
    health = judge.check_health()
    assert health.reachable is True
    assert health.model_available is True

    # Model missing -> recommends working installed vision model (llava ahead of gemma4:e4b,
    # and gemma4:e2b preferred whenever present)
    session.get.return_value = _mock_response(
        {"models": [{"name": "gemma4:e4b"}, {"name": "llava:latest"}]}
    )
    health2 = judge.check_health()
    assert health2.reachable is True
    assert health2.model_available is False
    assert health2.recommended_model == "llava:latest"
    assert pick_best_installed_vision_model(["gemma4:e4b", "llava:latest"]) == "llava:latest"
    assert (
        pick_best_installed_vision_model(["llava:latest", "gemma4:e2b"]) == "gemma4:e2b"
    )


def test_cold_start_timeout_switches_to_strict_warm_timeout_after_first_call() -> None:
    session = MagicMock(spec=requests.Session)
    session.post.return_value = _mock_response(
        {"message": {"content": '{"distracted": false, "reason": "Focused"}'}}
    )

    judge = OllamaJudge(timeout_s=8.0, cold_start_timeout_s=30.0, session=session)
    # First call (cold) uses 30s grace timeout
    judge.judge_frame(_make_dummy_frame())
    assert session.post.call_args.kwargs["timeout"] == 30.0

    # Second call (warm) uses strict 8s timeout
    judge.judge_frame(_make_dummy_frame())
    assert session.post.call_args.kwargs["timeout"] == 8.0

    # Unload resets warm state back to cold
    judge.unload_model()
    judge.judge_frame(_make_dummy_frame())
    assert session.post.call_args.kwargs["timeout"] == 30.0


def test_auto_fallback_on_404_switches_to_installed_model_and_retries() -> None:
    session = MagicMock(spec=requests.Session)
    resp_404 = MagicMock()
    resp_404.status_code = 404

    resp_200 = _mock_response(
        {"message": {"content": '{"distracted": true, "reason": "Holding smartphone"}'}}
    )
    session.post.side_effect = [resp_404, resp_200]
    session.get.return_value = _mock_response(
        {"models": [{"name": "gemma4:e4b"}, {"name": "llava:latest"}]}
    )

    judge = OllamaJudge(
        model="gemma4:e2b", auto_fallback_on_404=True, session=session
    )
    res = judge.judge_frame(_make_dummy_frame())

    assert res.distracted is True
    assert res.reason == "Holding smartphone"
    assert res.error is None
    assert judge.model == "llava:latest"
    assert session.post.call_count == 2
    assert session.post.call_args_list[1].kwargs["json"]["model"] == "llava:latest"


def test_encode_frame_brightens_dark_frame_in_memory() -> None:
    dark = np.full((480, 640, 3), 25, dtype=np.uint8)
    b64_dark = encode_frame_for_vlm(dark)
    decoded_dark = cv2.imdecode(
        np.frombuffer(base64.b64decode(b64_dark), dtype=np.uint8), cv2.IMREAD_COLOR
    )
    assert decoded_dark is not None
    assert decoded_dark.shape[:2] == (384, 384)
    assert float(decoded_dark.mean()) > 55.0

    normal = np.full((480, 640, 3), 128, dtype=np.uint8)
    b64_norm = encode_frame_for_vlm(normal)
    decoded_norm = cv2.imdecode(
        np.frombuffer(base64.b64decode(b64_norm), dtype=np.uint8), cv2.IMREAD_COLOR
    )
    assert decoded_norm is not None
    assert 124.0 <= float(decoded_norm.mean()) <= 132.0
