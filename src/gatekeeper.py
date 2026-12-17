"""Stage 1 MediaPipe Face Landmarker Gatekeeper (CPU-only, ~3 FPS).

Runs on a background QThread during active Focus sessions.
Tracks head pitch (looking down), head yaw (looking away), and face presence.
NEVER triggers the alarm directly — only flags suspicious posture after >= 1.5s
continuously and provides fresh in-memory frames for Stage 2 Ollama verification.
"""

from __future__ import annotations

import math
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtGui import QImage


DEFAULT_FPS = 3.0
DEFAULT_SUSPICIOUS_HOLD_S = 1.5
DEFAULT_FALLBACK_INTERVAL_S = 10.0
DEFAULT_PITCH_DOWN_THRESHOLD_DEG = 16.0
DEFAULT_YAW_AWAY_THRESHOLD_DEG = 26.0
FACE_LANDMARKER_FILENAME = "face_landmarker.task"

# Canonical 3D face model points (mm) for solvePnP head-pose estimation
# Indices match MediaPipe 468/478 Face Landmarker topology:
# 1: nose tip, 152: chin, 33: right eye outer, 263: left eye outer,
# 61: right mouth corner, 291: left mouth corner
_LANDMARK_IDS = (1, 152, 33, 263, 61, 291)
_MODEL_POINTS_3D = np.array(
    [
        (0.0, 0.0, 0.0),          # Nose tip
        (0.0, -330.0, -65.0),     # Chin
        (-225.0, 170.0, -135.0),  # Right eye outer corner (image left)
        (225.0, 170.0, -135.0),   # Left eye outer corner (image right)
        (-150.0, -150.0, -125.0), # Right mouth corner
        (150.0, -150.0, -125.0),  # Left mouth corner
    ],
    dtype=np.float64,
)


@dataclass
class PoseStatus:
    face_present: bool = False
    pitch_deg: float = 0.0  # negative = looking down, positive = looking up
    yaw_deg: float = 0.0    # negative = left, positive = right
    is_suspicious: bool = False
    suspicious_reason: str = "Focused"
    suspicious_duration_s: float = 0.0
    focused_duration_s: float = 0.0


def resolve_asset_path(filename: str) -> Path:
    """Resolve a bundled asset path for both source runs and PyInstaller frozen builds."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        candidate = Path(sys._MEIPASS) / "assets" / filename
        if candidate.is_file():
            return candidate
    project_root = Path(__file__).resolve().parent.parent
    return project_root / "assets" / filename


def rotation_matrix_to_pitch_yaw(rot_mat: np.ndarray) -> tuple[float, float]:
    """Extract (pitch_deg, yaw_deg) from a 3x3 rotation matrix.

    Returns angles in degrees where:
      - pitch_deg < 0 means looking down
      - abs(yaw_deg) > 0 means looking left/right away from camera
    """
    sy = math.sqrt(float(rot_mat[0, 0]) ** 2 + float(rot_mat[1, 0]) ** 2)
    singular = sy < 1e-6
    if not singular:
        pitch = math.atan2(float(rot_mat[2, 1]), float(rot_mat[2, 2]))
        yaw = math.atan2(float(-rot_mat[2, 0]), sy)
    else:
        pitch = math.atan2(float(-rot_mat[1, 2]), float(rot_mat[1, 1]))
        yaw = math.atan2(float(-rot_mat[2, 0]), sy)
    return math.degrees(pitch), math.degrees(yaw)


def estimate_head_pose_from_landmarks(
    landmarks_norm: list[tuple[float, float]],
    img_width: int,
    img_height: int,
) -> tuple[float, float]:
    """Estimate (pitch_deg, yaw_deg) from normalized 2D face landmarks.

    Uses OpenCV solvePnP on 6 canonical facial landmarks, combined with a
    lightweight vertical eye-nose-chin ratio guard for reliable downward-gaze
    detection across varying camera placements.
    """
    if len(landmarks_norm) <= max(_LANDMARK_IDS):
        return 0.0, 0.0

    image_points = np.array(
        [
            (landmarks_norm[idx][0] * img_width, landmarks_norm[idx][1] * img_height)
            for idx in _LANDMARK_IDS
        ],
        dtype=np.float64,
    )

    focal_length = float(img_width)
    center = (img_width / 2.0, img_height / 2.0)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, center[0]],
            [0.0, focal_length, center[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    ok, rvec, _tvec = cv2.solvePnP(
        _MODEL_POINTS_3D,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return 0.0, 0.0

    rot_mat, _ = cv2.Rodrigues(rvec)
    # Extract Euler angles via RQDecomp3x3 (degrees)
    angles, *_ = cv2.RQDecomp3x3(rot_mat)
    # Normalize angle wrap-around near +/-180 deg from OpenCV camera axes
    pitch_deg = float(angles[0])
    yaw_deg = float(angles[1])
    if pitch_deg > 90.0:
        pitch_deg -= 180.0
    elif pitch_deg < -90.0:
        pitch_deg += 180.0

    # Convention: negative pitch = looking down, positive = looking up
    # In OpenCV image coordinates (+y downward), nodding chin down tilts nose
    # lower relative to eye midpoint; align sign using landmark geometry.
    nose_y = image_points[0][1]
    eye_mid_y = 0.5 * (image_points[2][1] + image_points[3][1])
    chin_y = image_points[1][1]
    face_h = max(chin_y - eye_mid_y, 1.0)
    nose_ratio = (nose_y - eye_mid_y) / face_h  # ~0.42 straight ahead, >0.55 looking down

    # Convert nose ratio deviation into a gentle sanity-check pitch signal
    # (Straight ahead ~0.42 -> 0 deg; looking down ~0.62 -> -25 deg)
    ratio_pitch_deg = (0.42 - nose_ratio) * 125.0

    # Align solvePnP pitch sign with nose-ratio direction if inverted
    if abs(ratio_pitch_deg) > 8.0 and (pitch_deg * ratio_pitch_deg) < 0:
        pitch_deg = -pitch_deg

    # Blend gently so extreme solvePnP jitter cannot cause false flips
    blended_pitch = 0.65 * pitch_deg + 0.35 * ratio_pitch_deg
    return float(np.clip(blended_pitch, -75.0, 75.0)), float(np.clip(yaw_deg, -85.0, 85.0))


class _FacePoseDetector:
    """Wrapper supporting MediaPipe Tasks FaceLandmarker (primary) with fallbacks."""

    def __init__(self, model_path: Optional[Path] = None) -> None:
        self.backend_name: str = "none"
        self._landmarker = None
        self._legacy_mesh = None
        self._haar = None
        self._init_backend(model_path)

    def _init_backend(self, model_path: Optional[Path]) -> None:
        task_file = model_path or resolve_asset_path(FACE_LANDMARKER_FILENAME)

        # 1. Preferred: MediaPipe Tasks FaceLandmarker (CPU delegate)
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            if task_file.is_file():
                options = mp_vision.FaceLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(task_file)),
                    running_mode=mp_vision.RunningMode.IMAGE,
                    num_faces=1,
                    min_face_detection_confidence=0.45,
                    min_face_presence_confidence=0.45,
                    min_tracking_confidence=0.45,
                    output_facial_transformation_matrixes=True,
                )
                self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)
                self._mp = mp
                self.backend_name = "mediapipe_tasks"
                return
        except Exception:
            self._landmarker = None

        # 2. Fallback: Legacy mediapipe.solutions.face_mesh (older mediapipe versions)
        try:
            import mediapipe as mp

            if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
                self._legacy_mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=False,
                    max_num_faces=1,
                    refine_landmarks=False,
                    min_detection_confidence=0.45,
                    min_tracking_confidence=0.45,
                )
                self.backend_name = "mediapipe_solutions"
                return
        except Exception:
            self._legacy_mesh = None

        # 3. Last-resort fallback: OpenCV Haar cascade (presence detection only)
        try:
            cascade_path = os.path.join(
                cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
            )
            if os.path.isfile(cascade_path):
                self._haar = cv2.CascadeClassifier(cascade_path)
                self.backend_name = "opencv_haar"
        except Exception:
            self._haar = None

    def detect(self, frame_bgr: np.ndarray) -> tuple[bool, float, float]:
        """Return (face_present, pitch_deg, yaw_deg) for a BGR frame."""
        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        if self._landmarker is not None:
            mp_image = self._mp.Image(
                image_format=self._mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(frame_rgb),
            )
            result = self._landmarker.detect(mp_image)
            if not result.face_landmarks:
                return False, 0.0, 0.0

            lms = [(lm.x, lm.y) for lm in result.face_landmarks[0]]
            # Prefer MediaPipe 4x4 facial transformation matrix if returned
            if result.facial_transformation_matrixes:
                mat = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float64)
                if mat.shape == (4, 4):
                    pitch, yaw = rotation_matrix_to_pitch_yaw(mat[:3, :3])
                    # Cross-check downward pitch sign with landmark estimate
                    lm_pitch, lm_yaw = estimate_head_pose_from_landmarks(lms, w, h)
                    if abs(lm_pitch) > 8.0 and (pitch * lm_pitch) < 0:
                        pitch = -pitch
                    return True, float(np.clip(pitch, -75.0, 75.0)), float(np.clip(yaw, -85.0, 85.0))
            pitch, yaw = estimate_head_pose_from_landmarks(lms, w, h)
            return True, pitch, yaw

        if self._legacy_mesh is not None:
            result = self._legacy_mesh.process(frame_rgb)
            if not result.multi_face_landmarks:
                return False, 0.0, 0.0
            lms = [(lm.x, lm.y) for lm in result.multi_face_landmarks[0].landmark]
            pitch, yaw = estimate_head_pose_from_landmarks(lms, w, h)
            return True, pitch, yaw

        if self._haar is not None:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            faces = self._haar.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=4, minSize=(60, 60))
            return len(faces) > 0, 0.0, 0.0

        return False, 0.0, 0.0

    def close(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None
        if self._legacy_mesh is not None:
            try:
                self._legacy_mesh.close()
            except Exception:
                pass
            self._legacy_mesh = None


class GatekeeperThread(QThread):
    """Background webcam + MediaPipe head-pose monitor throttled to ~3 FPS."""

    posture_updated = pyqtSignal(object)         # PoseStatus
    suspicious_posture = pyqtSignal(object, object)  # (frame_bgr, PoseStatus)
    fallback_check = pyqtSignal(object, object)      # (frame_bgr, PoseStatus)
    preview_frame = pyqtSignal(object, object)       # (QImage, PoseStatus)
    camera_error = pyqtSignal(str)

    def __init__(
        self,
        camera_index: int = 0,
        fps: float = DEFAULT_FPS,
        suspicious_hold_s: float = DEFAULT_SUSPICIOUS_HOLD_S,
        fallback_interval_s: float = DEFAULT_FALLBACK_INTERVAL_S,
        pitch_down_threshold_deg: float = DEFAULT_PITCH_DOWN_THRESHOLD_DEG,
        yaw_away_threshold_deg: float = DEFAULT_YAW_AWAY_THRESHOLD_DEG,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.camera_index = camera_index
        self.fps = max(1.0, fps)
        self.suspicious_hold_s = suspicious_hold_s
        self.fallback_interval_s = fallback_interval_s
        self.pitch_down_threshold_deg = pitch_down_threshold_deg
        self.yaw_away_threshold_deg = yaw_away_threshold_deg

        self._stop_event = threading.Event()
        self._preview_enabled = False
        self._frame_lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None

    def set_preview_enabled(self, enabled: bool) -> None:
        self._preview_enabled = bool(enabled)

    def update_thresholds(
        self,
        fallback_interval_s: Optional[float] = None,
        pitch_down_threshold_deg: Optional[float] = None,
        yaw_away_threshold_deg: Optional[float] = None,
    ) -> None:
        if fallback_interval_s is not None:
            self.fallback_interval_s = max(2.0, float(fallback_interval_s))
        if pitch_down_threshold_deg is not None:
            self.pitch_down_threshold_deg = max(5.0, float(pitch_down_threshold_deg))
        if yaw_away_threshold_deg is not None:
            self.yaw_away_threshold_deg = max(10.0, float(yaw_away_threshold_deg))

    def get_latest_frame(self) -> Optional[np.ndarray]:
        """Return a thread-safe copy of the most recent webcam frame in memory."""
        with self._frame_lock:
            if self._latest_frame is None:
                return None
            return self._latest_frame.copy()

    def stop_monitoring(self) -> None:
        """Signal the loop to exit and wait cleanly for camera release."""
        self._stop_event.set()
        if self.isRunning():
            self.wait(3000)

    def _open_camera(self) -> Optional[cv2.VideoCapture]:
        if os.name == "nt":
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                return cap
            cap.release()

        cap = cv2.VideoCapture(self.camera_index)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        cap.release()
        return None

    def _classify_posture(
        self, face_present: bool, pitch_deg: float, yaw_deg: float
    ) -> tuple[bool, str]:
        if not face_present:
            return True, "No face detected"
        if pitch_deg <= -self.pitch_down_threshold_deg:
            return True, f"Looking down ({pitch_deg:.0f}°)"
        if abs(yaw_deg) >= self.yaw_away_threshold_deg:
            return True, f"Looking away ({yaw_deg:+.0f}°)"
        return False, "Focused posture"

    @staticmethod
    def _build_preview_qimage(frame_bgr: np.ndarray, status: PoseStatus) -> QImage:
        preview = cv2.resize(frame_bgr, (320, 240), interpolation=cv2.INTER_AREA)
        # Subtle dark header bar for readable head-pose status overlay
        overlay = preview.copy()
        cv2.rectangle(overlay, (0, 0), (320, 44), (18, 19, 22), -1)
        cv2.addWeighted(overlay, 0.72, preview, 0.28, 0, preview)

        color = (92, 196, 128) if not status.is_suspicious else (90, 168, 240)
        line1 = f"{status.suspicious_reason}"
        line2 = (
            f"Pitch {status.pitch_deg:+.0f} deg  |  Yaw {status.yaw_deg:+.0f} deg"
            if status.face_present
            else "Face: Not detected"
        )
        cv2.putText(
            preview, line1, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA
        )
        cv2.putText(
            preview, line2, (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (210, 214, 220), 1, cv2.LINE_AA
        )

        rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        return qimg.copy()

    def run(self) -> None:
        self._stop_event.clear()
        detector = _FacePoseDetector()
        cap: Optional[cv2.VideoCapture] = None

        try:
            cap = self._open_camera()
            if cap is None or not cap.isOpened():
                self.camera_error.emit(
                    "Webcam unavailable — check camera permissions or close other camera apps."
                )
                return

            frame_interval = 1.0 / self.fps
            suspicious_since: Optional[float] = None
            focused_since: Optional[float] = None
            last_suspicious_emit: float = 0.0
            last_fallback_emit: float = time.monotonic()

            while not self._stop_event.is_set():
                loop_start = time.monotonic()

                ok, frame = cap.read()
                if not ok or frame is None:
                    self._stop_event.wait(0.25)
                    continue

                with self._frame_lock:
                    self._latest_frame = frame

                face_present, pitch_deg, yaw_deg = detector.detect(frame)
                is_suspicious, reason = self._classify_posture(
                    face_present, pitch_deg, yaw_deg
                )

                now = time.monotonic()
                if is_suspicious:
                    if suspicious_since is None:
                        suspicious_since = now
                    focused_since = None
                    suspicious_dur = now - suspicious_since
                    focused_dur = 0.0
                else:
                    if focused_since is None:
                        focused_since = now
                    suspicious_since = None
                    focused_dur = now - focused_since
                    suspicious_dur = 0.0

                status = PoseStatus(
                    face_present=face_present,
                    pitch_deg=pitch_deg,
                    yaw_deg=yaw_deg,
                    is_suspicious=is_suspicious,
                    suspicious_reason=reason,
                    suspicious_duration_s=suspicious_dur,
                    focused_duration_s=focused_dur,
                )

                self.posture_updated.emit(status)

                # Stage 1 rule: emit suspicious_posture only after >= 1.5s continuously
                if (
                    is_suspicious
                    and suspicious_dur >= self.suspicious_hold_s
                    and (now - last_suspicious_emit) >= 2.0
                ):
                    last_suspicious_emit = now
                    self.suspicious_posture.emit(frame.copy(), status)

                # Periodic low-frequency fallback timer (default 10s) to catch upright phone use
                if (
                    self.fallback_interval_s > 0
                    and (now - last_fallback_emit) >= self.fallback_interval_s
                ):
                    last_fallback_emit = now
                    self.fallback_check.emit(frame.copy(), status)

                if self._preview_enabled:
                    qimg = self._build_preview_qimage(frame, status)
                    self.preview_frame.emit(qimg, status)

                elapsed = time.monotonic() - loop_start
                sleep_s = frame_interval - elapsed
                if sleep_s > 0:
                    self._stop_event.wait(sleep_s)
        finally:
            # Always release webcam and MediaPipe resources cleanly
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            detector.close()
            with self._frame_lock:
                self._latest_frame = None
