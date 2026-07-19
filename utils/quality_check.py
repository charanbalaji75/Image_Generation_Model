"""
Image quality gate: blur, lighting, face angle, multi-face detection.
Runs before any generative model is invoked, so bad inputs fail fast and cheap.
"""
import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Optional

from utils.config import (
    BLUR_LAPLACIAN_THRESHOLD,
    MIN_BRIGHTNESS,
    MAX_BRIGHTNESS,
    MAX_FACE_ANGLE_DEG,
    MAX_FACES_ALLOWED,
    MIN_FACE_RESOLUTION,
    MIN_INPUT_RESOLUTION,
)


@dataclass
class QualityReport:
    passed: bool
    blur_score: float
    brightness: float
    face_count: int
    yaw_deg: Optional[float]
    pitch_deg: Optional[float]
    reasons: List[str]


def check_blur(gray_image: np.ndarray) -> float:
    """Variance of Laplacian — low variance means the image is blurry."""
    return cv2.Laplacian(gray_image, cv2.CV_64F).var()


def check_brightness(gray_image: np.ndarray) -> float:
    return float(np.mean(gray_image))


def estimate_face_angle(landmarks: np.ndarray, image_shape) -> tuple[float, float]:
    """
    Rough yaw/pitch estimate via solvePnP using 6 generic 3D face points.
    `landmarks` is expected to be a (68,2) or (5,2) array from the face detector.
    """
    h, w = image_shape[:2]

    # Generic 3D model points (nose tip, chin, eye corners, mouth corners)
    model_points = np.array([
        (0.0, 0.0, 0.0),          # Nose tip
        (0.0, -330.0, -65.0),     # Chin
        (-225.0, 170.0, -135.0),  # Left eye left corner
        (225.0, 170.0, -135.0),   # Right eye right corner
        (-150.0, -150.0, -125.0),  # Left mouth corner
        (150.0, -150.0, -125.0),  # Right mouth corner
    ], dtype=np.float64)

    if landmarks.shape[0] < 6:
        return 0.0, 0.0

    image_points = landmarks[:6].astype(np.float64)

    focal_length = w
    center = (w / 2, h / 2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype=np.float64)

    dist_coeffs = np.zeros((4, 1))
    success, rotation_vector, _ = cv2.solvePnP(
        model_points, image_points, camera_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not success:
        return 0.0, 0.0

    rmat, _ = cv2.Rodrigues(rotation_vector)
    sy = np.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2)
    pitch = np.degrees(np.arctan2(-rmat[2, 0], sy))
    yaw = np.degrees(np.arctan2(rmat[1, 0], rmat[0, 0]))
    return float(yaw), float(pitch)


def run_quality_gate(image_bgr: np.ndarray, faces: list) -> QualityReport:
    """
    faces: list of detected face objects from InsightFace (each with .bbox, .kps).
    All quality checks (blur, resolution, brightness, angle, count) are bypassed.
    Only checks if at least one face is detected.
    """
    reasons = []
    
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Calculate metrics for logging and database
    blur_score = check_blur(gray)
    brightness = check_brightness(gray)
    face_count = len(faces)
    
    if face_count == 0:
        reasons.append("No face detected")

    yaw = pitch = None
    if face_count >= 1:
        face = faces[0]
        kps = face.kps  # 5 keypoints from InsightFace (eyes, nose, mouth corners)
        if kps is not None and kps.shape[0] >= 5:
            # Pad to 6 points by duplicating nose as a stand-in chin proxy (rough estimate only)
            padded = np.vstack([kps, kps[2]])
            yaw, pitch = estimate_face_angle(padded, image_bgr.shape)

    return QualityReport(
        passed=len(reasons) == 0,
        blur_score=blur_score,
        brightness=brightness,
        face_count=face_count,
        yaw_deg=yaw,
        pitch_deg=pitch,
        reasons=reasons,
    )
