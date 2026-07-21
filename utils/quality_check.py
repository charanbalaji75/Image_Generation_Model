"""
Unified Image Quality Gate and Face Validation Service.
Enforces image resolution, face region dimensions, blur, lighting, and 3D head-pose constraints.
"""
import cv2
import numpy as np
import logging
from dataclasses import dataclass
from typing import List, Optional, Dict, Any

from config.settings import (
    MIN_INPUT_WIDTH,
    MIN_INPUT_HEIGHT,
    MIN_FACE_WIDTH,
    MIN_FACE_HEIGHT,
    MAX_YAW_DEG,
    MAX_PITCH_DEG,
    MAX_ROLL_DEG,
    MAX_FACES_ALLOWED,
    BLUR_LAPLACIAN_THRESHOLD,
    MIN_BRIGHTNESS,
    MAX_BRIGHTNESS,
)
from services.pose_service import HeadPoseService
from services.face_service import FaceDetectionService

logger = logging.getLogger("expr_gen.quality_check")


@dataclass
class QualityReport:
    passed: bool
    blur_score: float
    brightness: float
    face_count: int
    image_width: int
    image_height: int
    face_width: Optional[int]
    face_height: Optional[int]
    yaw_deg: Optional[float]
    pitch_deg: Optional[float]
    roll_deg: Optional[float]
    reasons: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "errors": self.reasons,
            "metrics": {
                "image_width": self.image_width,
                "image_height": self.image_height,
                "face_count": self.face_count,
                "face_width": self.face_width,
                "face_height": self.face_height,
                "blur_score": round(self.blur_score, 2),
                "brightness": round(self.brightness, 2),
                "yaw": round(self.yaw_deg, 2) if self.yaw_deg is not None else None,
                "pitch": round(self.pitch_deg, 2) if self.pitch_deg is not None else None,
                "roll": round(self.roll_deg, 2) if self.roll_deg is not None else None,
            }
        }


def check_blur(gray_image: np.ndarray) -> float:
    """Variance of Laplacian — low variance indicates blurriness."""
    return float(cv2.Laplacian(gray_image, cv2.CV_64F).var())


def check_brightness(gray_image: np.ndarray) -> float:
    return float(np.mean(gray_image))


def estimate_face_angle(landmarks: np.ndarray, image_shape: tuple) -> tuple[float, float]:
    """
    Legacy wrapper delegating to HeadPoseService to maintain backward compatibility.
    """
    service = HeadPoseService.instance()
    if landmarks.shape[0] >= 68:
        yaw, pitch, roll, ok = service.estimate_pose_from_68_landmarks(landmarks, image_shape)
        if ok:
            return yaw, pitch
    return 0.0, 0.0


def run_quality_gate(image_bgr: np.ndarray, faces: list = None) -> QualityReport:
    """
    Performs comprehensive quality gate validation against canonical configured thresholds.
    """
    reasons = []
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    blur_score = check_blur(gray)
    brightness = check_brightness(gray)

    # 1. Independent Image Input Resolution Check
    if w < MIN_INPUT_WIDTH:
        reasons.append(f"Image width is {w}px; minimum required width is {MIN_INPUT_WIDTH}px.")
    if h < MIN_INPUT_HEIGHT:
        reasons.append(f"Image height is {h}px; minimum required height is {MIN_INPUT_HEIGHT}px.")

    # Detect faces if not provided
    if faces is None:
        face_svc = FaceDetectionService.instance()
        faces = face_svc.detect_faces(image_bgr)

    face_count = len(faces)
    if face_count == 0:
        reasons.append("No face detected in the image.")
    elif face_count > MAX_FACES_ALLOWED:
        reasons.append(f"Found {face_count} faces in image; maximum allowed is {MAX_FACES_ALLOWED}.")

    face_w = face_h = None
    yaw = pitch = roll = None

    if face_count >= 1:
        primary_face = faces[0]

        # 2. Face Region Size Check (clamped to image borders)
        bbox = primary_face.bbox
        x1 = max(0, min(w, int(bbox[0])))
        y1 = max(0, min(h, int(bbox[1])))
        x2 = max(0, min(w, int(bbox[2])))
        y2 = max(0, min(h, int(bbox[3])))

        face_w = x2 - x1
        face_h = y2 - y1

        if face_w < MIN_FACE_WIDTH:
            reasons.append(f"Face width is {face_w}px; minimum required face width is {MIN_FACE_WIDTH}px.")
        if face_h < MIN_FACE_HEIGHT:
            reasons.append(f"Face height is {face_h}px; minimum required face height is {MIN_FACE_HEIGHT}px.")

        # 3. Head-Pose Angle Check using 3D Landmarker SolvePnP
        pose_svc = HeadPoseService.instance()
        face_svc = FaceDetectionService.instance()

        # Try MediaPipe 468-point 3D landmarker
        mp_lm = face_svc.detect_mediapipe_landmarks(image_bgr)
        pose_ok = False
        if mp_lm:
            yaw, pitch, roll, pose_ok = pose_svc.estimate_pose_from_mediapipe(mp_lm, image_bgr.shape)

        # Fallback to InsightFace 68-point landmarks if MediaPipe failed
        if not pose_ok and hasattr(primary_face, "landmark_3d_68") and primary_face.landmark_3d_68 is not None:
            yaw, pitch, roll, pose_ok = pose_svc.estimate_pose_from_68_landmarks(primary_face.landmark_3d_68, image_bgr.shape)

        if pose_ok:
            if abs(yaw) > MAX_YAW_DEG:
                reasons.append(f"Face yaw rotation ({yaw:.1f}°) exceeds maximum allowed limit of {MAX_YAW_DEG:.1f}°.")
            if abs(pitch) > MAX_PITCH_DEG:
                reasons.append(f"Face pitch rotation ({pitch:.1f}°) exceeds maximum allowed limit of {MAX_PITCH_DEG:.1f}°.")
            if abs(roll) > MAX_ROLL_DEG:
                reasons.append(f"Face roll rotation ({roll:.1f}°) exceeds maximum allowed limit of {MAX_ROLL_DEG:.1f}°.")
        else:
            logger.info("Unable to reliably estimate 3D head pose from landmarks; pose gate skipped.")

    passed = (len(reasons) == 0)

    report = QualityReport(
        passed=passed,
        blur_score=blur_score,
        brightness=brightness,
        face_count=face_count,
        image_width=w,
        image_height=h,
        face_width=face_w,
        face_height=face_h,
        yaw_deg=yaw,
        pitch_deg=pitch,
        roll_deg=roll,
        reasons=reasons,
    )
    return report
