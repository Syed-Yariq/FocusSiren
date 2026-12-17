"""Stage 1 MediaPipe Gatekeeper: Face Landmarker (calibrated pitch/yaw) + Hand Landmarker.

Runs on a background QThread during active Focus sessions (~3 FPS, CPU-only).
Supports angled/vertical-monitor webcams via baseline pose calibration and
Pitch-Only Multi-Monitor mode, plus MediaPipe HandLandmarker phone-grip detection.
NEVER triggers the alarm directly — only flags suspicious posture after >= 1.5s
continuously and provides fresh in-memory frames for Stage 2 Ollama verification.
"""

from __future__ import annotations

import math
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtGui import QImage


DEFAULT_FPS = 24.0
DEFAULT_SUSPICIOUS_HOLD_S = 1.5
DEFAULT_FALLBACK_INTERVAL_S = 10.0
DEFAULT_PITCH_DROP_THRESHOLD_DEG = 12.0
DEFAULT_YAW_AWAY_THRESHOLD_DEG = 35.0
FACE_LANDMARKER_FILENAME = "face_landmarker.task"
HAND_LANDMARKER_FILENAME = "hand_landmarker.task"

# Canonical 3D face model points (mm) for solvePnP head-pose estimation
_LANDMARK_IDS = (1, 152, 33, 263, 61, 291)
_MODEL_POINTS_3D = np.array(
    [
        (0.0, 0.0, 0.0),          # Nose tip
        (0.0, -330.0, -65.0),     # Chin
        (-225.0, 170.0, -135.0),  # Right eye outer corner
        (225.0, 170.0, -135.0),   # Left eye outer corner
        (-150.0, -150.0, -125.0), # Right mouth corner
        (150.0, -150.0, -125.0),  # Left mouth corner
    ],
    dtype=np.float64,
)


@dataclass
class PoseStatus:
    face_present: bool = False
    pitch_deg: float = 0.0       # raw pitch (negative = looking down)
    yaw_deg: float = 0.0         # raw yaw
    rel_pitch_deg: float = 0.0   # pitch relative to calibrated baseline
    rel_yaw_deg: float = 0.0     # yaw relative to calibrated baseline
    baseline_pitch_deg: float = 0.0
    baseline_yaw_deg: float = 0.0
    calibrated: bool = False
    hand_phone_pose: bool = False
    hands_detected: int = 0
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
    """Extract (pitch_deg, yaw_deg) from a 3x3 rotation matrix."""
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
    """Estimate (pitch_deg, yaw_deg) from normalized 2D face landmarks."""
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
    angles, *_ = cv2.RQDecomp3x3(rot_mat)
    pitch_deg = float(angles[0])
    yaw_deg = float(angles[1])
    if pitch_deg > 90.0:
        pitch_deg -= 180.0
    elif pitch_deg < -90.0:
        pitch_deg += 180.0

    nose_y = image_points[0][1]
    eye_mid_y = 0.5 * (image_points[2][1] + image_points[3][1])
    chin_y = image_points[1][1]
    face_h = max(chin_y - eye_mid_y, 1.0)
    nose_ratio = (nose_y - eye_mid_y) / face_h
    ratio_pitch_deg = (0.42 - nose_ratio) * 125.0

    if abs(ratio_pitch_deg) > 8.0 and (pitch_deg * ratio_pitch_deg) < 0:
        pitch_deg = -pitch_deg

    blended_pitch = 0.65 * pitch_deg + 0.35 * ratio_pitch_deg
    return float(np.clip(blended_pitch, -75.0, 75.0)), float(np.clip(yaw_deg, -85.0, 85.0))


def classify_phone_hand_landmarks(
    hands_norm: list[list[tuple[float, float]]],
) -> tuple[bool, list[tuple[float, float, float, float]]]:
    """Detect whether raised hand landmarks resemble a phone-holding/scrolling grip.

    Returns (is_phone_grip, normalized_bboxes[(x1, y1, x2, y2), ...]).
    Stage 1 only flags suspicious posture for Stage 2 Ollama verification — it
    never triggers the alarm by itself.
    """
    if not hands_norm:
        return False, []

    valid_boxes: list[tuple[float, float, float, float]] = []
    curled_hands = 0

    for lms in hands_norm:
        if len(lms) < 21:
            continue
        xs = [p[0] for p in lms]
        ys = [p[1] for p in lms]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        bw = x2 - x1
        bh = y2 - y1

        # Ignore tiny edge noise
        if max(bw, bh) < 0.08:
            continue

        valid_boxes.append((x1, y1, x2, y2))

        # Check curled/cradling grip: distance from fingertips (8, 12, 16, 20) to
        # wrist (0) vs MCP knuckles (5, 9, 13, 17) to wrist (0), or thumb (4)
        # positioned near index/middle fingers (scrolling/holding posture).
        wrist = lms[0]
        mcp_dists = []
        tip_dists = []
        for mcp_i, tip_i in ((5, 8), (9, 12), (13, 16), (17, 20)):
            dm = math.hypot(lms[mcp_i][0] - wrist[0], lms[mcp_i][1] - wrist[1])
            dt = math.hypot(lms[tip_i][0] - wrist[0], lms[tip_i][1] - wrist[1])
            mcp_dists.append(dm)
            tip_dists.append(dt)

        avg_mcp = sum(mcp_dists) / 4.0
        avg_tip = sum(tip_dists) / 4.0
        curl_ratio = avg_tip / max(avg_mcp, 1e-4)

        # Open flat palm has curl_ratio ~1.8-2.1; holding/scrolling a phone curls
        # fingers inward (curl_ratio < 1.68) OR hand is held upright in torso/chest zone.
        center_y = 0.5 * (y1 + y2)
        in_phone_zone = 0.25 <= center_y <= 0.98
        if in_phone_zone and (curl_ratio < 1.72 or len(hands_norm) >= 2):
            curled_hands += 1

    # Two raised hands in frame OR at least one hand in phone-grip zone
    is_phone_grip = (len(valid_boxes) >= 2) or (curled_hands >= 1)
    return is_phone_grip, valid_boxes


class _FacePoseDetector:
    """MediaPipe Tasks FaceLandmarker + HandLandmarker (CPU delegate) with fallbacks."""

    def __init__(
        self,
        face_model_path: Optional[Path] = None,
        hand_model_path: Optional[Path] = None,
    ) -> None:
        self.backend_name: str = "none"
        self.hand_backend_ready: bool = False
        self._mp = None
        self._landmarker = None
        self._hand_landmarker = None
        self._legacy_mesh = None
        self._haar = None
        self._init_backends(face_model_path, hand_model_path)

    def _init_backends(
        self,
        face_model_path: Optional[Path],
        hand_model_path: Optional[Path],
    ) -> None:
        face_task = face_model_path or resolve_asset_path(FACE_LANDMARKER_FILENAME)
        hand_task = hand_model_path or resolve_asset_path(HAND_LANDMARKER_FILENAME)

        # 1. Preferred: MediaPipe Tasks FaceLandmarker + HandLandmarker
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            self._mp = mp
            if face_task.is_file():
                options = mp_vision.FaceLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(face_task)),
                    running_mode=mp_vision.RunningMode.IMAGE,
                    num_faces=1,
                    min_face_detection_confidence=0.45,
                    min_face_presence_confidence=0.45,
                    min_tracking_confidence=0.45,
                    output_facial_transformation_matrixes=True,
                )
                self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)
                self.backend_name = "mediapipe_tasks"

            if hand_task.is_file():
                hand_opts = mp_vision.HandLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(hand_task)),
                    running_mode=mp_vision.RunningMode.IMAGE,
                    num_hands=2,
                    min_hand_detection_confidence=0.45,
                    min_hand_presence_confidence=0.45,
                    min_tracking_confidence=0.45,
                )
                self._hand_landmarker = mp_vision.HandLandmarker.create_from_options(
                    hand_opts
                )
                self.hand_backend_ready = True

            if self._landmarker is not None:
                return
        except Exception:
            self._landmarker = None

        # 2. Fallback: Legacy mediapipe.solutions.face_mesh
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

        # 3. Last-resort fallback: OpenCV Haar cascade
        try:
            cascade_path = os.path.join(
                cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
            )
            if os.path.isfile(cascade_path):
                self._haar = cv2.CascadeClassifier(cascade_path)
                self.backend_name = "opencv_haar"
        except Exception:
            self._haar = None

    def detect(
        self, frame_bgr: np.ndarray, detect_hands: bool = True
    ) -> tuple[bool, float, float, bool, list[tuple[float, float, float, float]]]:
        """Return (face_present, pitch_deg, yaw_deg, hand_phone_pose, hand_boxes)."""
        # Downscale for Stage 1 MediaPipe so 24-30 FPS stays ultra-fast and low-CPU
        # while Stage 2 Ollama still receives the full-resolution in-memory frame.
        orig_h, orig_w = frame_bgr.shape[:2]
        if orig_w > 384:
            scale = 384.0 / orig_w
            detect_bgr = cv2.resize(
                frame_bgr,
                (384, max(1, int(orig_h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            detect_bgr = frame_bgr

        h, w = detect_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(detect_bgr, cv2.COLOR_BGR2RGB)
        mp_image = None

        face_present = False
        pitch_deg = 0.0
        yaw_deg = 0.0
        hand_phone_pose = False
        hand_boxes: list[tuple[float, float, float, float]] = []

        if self._mp is not None and (
            self._landmarker is not None or (detect_hands and self._hand_landmarker is not None)
        ):
            mp_image = self._mp.Image(
                image_format=self._mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(frame_rgb),
            )

        # Face landmarks & head pose
        if self._landmarker is not None and mp_image is not None:
            result = self._landmarker.detect(mp_image)
            if result.face_landmarks:
                face_present = True
                lms = [(lm.x, lm.y) for lm in result.face_landmarks[0]]
                if result.facial_transformation_matrixes:
                    mat = np.asarray(
                        result.facial_transformation_matrixes[0], dtype=np.float64
                    )
                    if mat.shape == (4, 4):
                        p, y = rotation_matrix_to_pitch_yaw(mat[:3, :3])
                        lm_p, _ = estimate_head_pose_from_landmarks(lms, w, h)
                        if abs(lm_p) > 8.0 and (p * lm_p) < 0:
                            p = -p
                        pitch_deg = float(np.clip(p, -75.0, 75.0))
                        yaw_deg = float(np.clip(y, -85.0, 85.0))
                    else:
                        pitch_deg, yaw_deg = estimate_head_pose_from_landmarks(lms, w, h)
                else:
                    pitch_deg, yaw_deg = estimate_head_pose_from_landmarks(lms, w, h)
        elif self._legacy_mesh is not None:
            result = self._legacy_mesh.process(frame_rgb)
            if result.multi_face_landmarks:
                face_present = True
                lms = [(lm.x, lm.y) for lm in result.multi_face_landmarks[0].landmark]
                pitch_deg, yaw_deg = estimate_head_pose_from_landmarks(lms, w, h)
        elif self._haar is not None:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            faces = self._haar.detectMultiScale(
                gray, scaleFactor=1.2, minNeighbors=4, minSize=(60, 60)
            )
            face_present = len(faces) > 0

        # Hand landmarks (phone-grip posture cue)
        if detect_hands and self._hand_landmarker is not None and mp_image is not None:
            try:
                hand_res = self._hand_landmarker.detect(mp_image)
                if hand_res.hand_landmarks:
                    hands_norm = [
                        [(lm.x, lm.y) for lm in hand] for hand in hand_res.hand_landmarks
                    ]
                    hand_phone_pose, hand_boxes = classify_phone_hand_landmarks(
                        hands_norm
                    )
            except Exception:
                hand_phone_pose = False
                hand_boxes = []

        return face_present, pitch_deg, yaw_deg, hand_phone_pose, hand_boxes

    def close(self) -> None:
        for attr in ("_landmarker", "_hand_landmarker", "_legacy_mesh"):
            obj = getattr(self, attr, None)
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
                setattr(self, attr, None)


class GatekeeperThread(QThread):
    """Background webcam + MediaPipe Face & Hand monitor throttled to ~3 FPS."""

    posture_updated = pyqtSignal(object)              # PoseStatus
    suspicious_posture = pyqtSignal(object, object)   # (frame_bgr, PoseStatus)
    fallback_check = pyqtSignal(object, object)       # (frame_bgr, PoseStatus)
    preview_frame = pyqtSignal(object, object)        # (QImage, PoseStatus)
    camera_error = pyqtSignal(str)

    def __init__(
        self,
        camera_index: int = 0,
        fps: float = DEFAULT_FPS,
        suspicious_hold_s: float = DEFAULT_SUSPICIOUS_HOLD_S,
        fallback_interval_s: float = DEFAULT_FALLBACK_INTERVAL_S,
        pitch_drop_threshold_deg: float = DEFAULT_PITCH_DROP_THRESHOLD_DEG,
        yaw_away_threshold_deg: float = DEFAULT_YAW_AWAY_THRESHOLD_DEG,
        ignore_yaw: bool = True,
        detect_hands: bool = True,
        baseline_pitch_deg: Optional[float] = None,
        baseline_yaw_deg: Optional[float] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.camera_index = camera_index
        self.fps = max(1.0, fps)
        self.suspicious_hold_s = suspicious_hold_s
        self.fallback_interval_s = fallback_interval_s
        self.pitch_drop_threshold_deg = pitch_drop_threshold_deg
        self.yaw_away_threshold_deg = yaw_away_threshold_deg
        self.ignore_yaw = ignore_yaw
        self.detect_hands = detect_hands

        self._baseline_pitch: Optional[float] = baseline_pitch_deg
        self._baseline_yaw: Optional[float] = baseline_yaw_deg
        self._calibrate_requested = threading.Event()
        if baseline_pitch_deg is None:
            # Auto-calibrate on the first few detected face frames so angled/vertical
            # monitor webcams (e.g. -20 to -50 deg) work seamlessly out of the box.
            self._calibrate_requested.set()

        self._stop_event = threading.Event()
        self._preview_enabled = False
        self._frame_lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None

    def request_calibration(self) -> None:
        """Recalibrate baseline focused pitch/yaw using the next few face frames."""
        self._calibrate_requested.set()

    def get_baseline(self) -> tuple[Optional[float], Optional[float]]:
        return self._baseline_pitch, self._baseline_yaw

    def set_preview_enabled(self, enabled: bool) -> None:
        self._preview_enabled = bool(enabled)

    def update_thresholds(
        self,
        fps: Optional[float] = None,
        fallback_interval_s: Optional[float] = None,
        pitch_drop_threshold_deg: Optional[float] = None,
        yaw_away_threshold_deg: Optional[float] = None,
        ignore_yaw: Optional[bool] = None,
        detect_hands: Optional[bool] = None,
    ) -> None:
        if fps is not None:
            self.fps = float(np.clip(fps, 3.0, 30.0))
        if fallback_interval_s is not None:
            self.fallback_interval_s = max(2.0, float(fallback_interval_s))
        if pitch_drop_threshold_deg is not None:
            self.pitch_drop_threshold_deg = max(4.0, float(pitch_drop_threshold_deg))
        if yaw_away_threshold_deg is not None:
            self.yaw_away_threshold_deg = max(10.0, float(yaw_away_threshold_deg))
        if ignore_yaw is not None:
            self.ignore_yaw = bool(ignore_yaw)
        if detect_hands is not None:
            self.detect_hands = bool(detect_hands)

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
                cap.set(cv2.CAP_PROP_FPS, self.fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                return cap
            cap.release()

        cap = cv2.VideoCapture(self.camera_index)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        cap.release()
        return None

    def _classify_posture(
        self,
        face_present: bool,
        rel_pitch_deg: float,
        rel_yaw_deg: float,
        hand_phone_pose: bool,
    ) -> tuple[bool, str]:
        if hand_phone_pose:
            return True, "Hand in phone posture"
        if not face_present:
            return True, "No face detected"
        if rel_pitch_deg <= -self.pitch_drop_threshold_deg:
            return True, f"Looking down (Δ{rel_pitch_deg:+.0f}°)"
        if not self.ignore_yaw and abs(rel_yaw_deg) >= self.yaw_away_threshold_deg:
            return True, f"Looking away (Δ{rel_yaw_deg:+.0f}°)"
        return False, "Focused posture"

    @staticmethod
    def _build_preview_qimage(
        frame_bgr: np.ndarray,
        status: PoseStatus,
        hand_boxes: list[tuple[float, float, float, float]],
    ) -> QImage:
        preview = cv2.resize(frame_bgr, (320, 240), interpolation=cv2.INTER_AREA)

        # Draw subtle hand boxes when hands are detected
        for x1, y1, x2, y2 in hand_boxes:
            p1 = (int(x1 * 320), int(y1 * 240))
            p2 = (int(x2 * 320), int(y2 * 240))
            box_color = (90, 175, 245) if status.hand_phone_pose else (110, 195, 135)
            cv2.rectangle(preview, p1, p2, box_color, 1)

        overlay = preview.copy()
        cv2.rectangle(overlay, (0, 0), (320, 48), (18, 19, 22), -1)
        cv2.addWeighted(overlay, 0.74, preview, 0.26, 0, preview)

        color = (92, 196, 128) if not status.is_suspicious else (90, 168, 240)
        line1 = status.suspicious_reason
        if status.face_present:
            hand_tag = "Hand: Phone" if status.hand_phone_pose else "Hand: Clear"
            line2 = (
                f"Pitch {status.pitch_deg:+.0f} (d{status.rel_pitch_deg:+.0f}) | {hand_tag}"
            )
        else:
            line2 = "Face: Not detected"

        cv2.putText(
            preview, line1, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 1, cv2.LINE_AA
        )
        cv2.putText(
            preview, line2, (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (210, 214, 220), 1, cv2.LINE_AA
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

            suspicious_since: Optional[float] = None
            focused_since: Optional[float] = None
            last_suspicious_emit: float = 0.0
            last_fallback_emit: float = time.monotonic()

            cal_pitches: list[float] = []
            cal_yaws: list[float] = []

            while not self._stop_event.is_set():
                loop_start = time.monotonic()
                frame_interval = 1.0 / max(1.0, self.fps)

                ok, frame = cap.read()
                if not ok or frame is None:
                    self._stop_event.wait(0.05)
                    continue

                with self._frame_lock:
                    self._latest_frame = frame

                face_present, pitch_deg, yaw_deg, hand_phone_pose, hand_boxes = (
                    detector.detect(frame, detect_hands=self.detect_hands)
                )

                # Collect ~0.5s of samples whenever calibration is requested
                cal_target = max(3, int(round(self.fps * 0.5)))
                if self._calibrate_requested.is_set():
                    if face_present:
                        cal_pitches.append(pitch_deg)
                        cal_yaws.append(yaw_deg)
                        if len(cal_pitches) >= cal_target:
                            self._baseline_pitch = float(np.median(cal_pitches))
                            self._baseline_yaw = float(np.median(cal_yaws))
                            cal_pitches.clear()
                            cal_yaws.clear()
                            self._calibrate_requested.clear()
                else:
                    cal_pitches.clear()
                    cal_yaws.clear()

                base_pitch = self._baseline_pitch if self._baseline_pitch is not None else 0.0
                base_yaw = self._baseline_yaw if self._baseline_yaw is not None else 0.0
                rel_pitch = pitch_deg - base_pitch
                rel_yaw = yaw_deg - base_yaw

                is_suspicious, reason = self._classify_posture(
                    face_present, rel_pitch, rel_yaw, hand_phone_pose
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
                    rel_pitch_deg=rel_pitch,
                    rel_yaw_deg=rel_yaw,
                    baseline_pitch_deg=base_pitch,
                    baseline_yaw_deg=base_yaw,
                    calibrated=self._baseline_pitch is not None,
                    hand_phone_pose=hand_phone_pose,
                    hands_detected=len(hand_boxes),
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

                # Periodic low-frequency fallback timer (default 10s)
                if (
                    self.fallback_interval_s > 0
                    and (now - last_fallback_emit) >= self.fallback_interval_s
                ):
                    last_fallback_emit = now
                    self.fallback_check.emit(frame.copy(), status)

                if self._preview_enabled:
                    qimg = self._build_preview_qimage(frame, status, hand_boxes)
                    self.preview_frame.emit(qimg, status)

                elapsed = time.monotonic() - loop_start
                sleep_s = frame_interval - elapsed
                if sleep_s > 0:
                    self._stop_event.wait(sleep_s)
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            detector.close()
            with self._frame_lock:
                self._latest_frame = None
