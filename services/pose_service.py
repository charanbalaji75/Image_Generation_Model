"""
Head-Pose Estimation Service using 3D-to-2D solvePnP projection.
Calculates accurate yaw, pitch, and roll angles in degrees from 3D facial landmarker mesh.
"""
import cv2
import numpy as np
import threading
import logging
from typing import Tuple, Optional, Dict, Any

from config.settings import MAX_YAW_DEG, MAX_PITCH_DEG, MAX_ROLL_DEG

logger = logging.getLogger("expr_gen.pose_service")

# Canonical 3D facial model points (in mm)
MODEL_POINTS_3D = np.array([
    (0.0, 0.0, 0.0),          # Nose tip
    (0.0, -330.0, -65.0),     # Chin
    (-225.0, 170.0, -135.0),  # Left eye outer corner
    (225.0, 170.0, -135.0),   # Right eye outer corner
    (-150.0, -150.0, -125.0), # Left mouth corner
    (150.0, -150.0, -125.0),  # Right mouth corner
], dtype=np.float64)


class HeadPoseService:
    _instance = None
    _lock = threading.Lock()

    @classmethod
    def instance(cls) -> "HeadPoseService":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def estimate_pose_from_mediapipe(
        self,
        mp_landmarks: list,
        image_shape: Tuple[int, int, int]
    ) -> Tuple[Optional[float], Optional[float], Optional[float], bool]:
        """
        Estimates yaw, pitch, roll using MediaPipe 468-point 3D landmarker mesh.
        
        Indices used:
            Nose tip: 1
            Chin: 152
            Left eye outer corner: 33
            Right eye outer corner: 263
            Left mouth corner: 61
            Right mouth corner: 291
        """
        if not mp_landmarks or len(mp_landmarks) < 292:
            return None, None, None, False

        h, w = image_shape[:2]

        try:
            image_points = np.array([
                (mp_landmarks[1].x * w, mp_landmarks[1].y * h),     # Nose tip
                (mp_landmarks[152].x * w, mp_landmarks[152].y * h), # Chin
                (mp_landmarks[33].x * w, mp_landmarks[33].y * h),   # Left eye corner
                (mp_landmarks[263].x * w, mp_landmarks[263].y * h), # Right eye corner
                (mp_landmarks[61].x * w, mp_landmarks[61].y * h),   # Left mouth corner
                (mp_landmarks[291].x * w, mp_landmarks[291].y * h)  # Right mouth corner
            ], dtype=np.float64)

            return self._solve_pnp(image_points, (h, w))
        except Exception as e:
            logger.warning(f"MediaPipe solvePnP pose estimation failed: {e}")
            return None, None, None, False

    def estimate_pose_from_68_landmarks(
        self,
        landmarks_68: np.ndarray,
        image_shape: Tuple[int, int, int]
    ) -> Tuple[Optional[float], Optional[float], Optional[float], bool]:
        """
        Estimates yaw, pitch, roll using standard 68-point 2D/3D landmarks.
        
        Indices:
            Nose tip: 30
            Chin: 8
            Left eye outer corner: 36
            Right eye outer corner: 45
            Left mouth corner: 48
            Right mouth corner: 54
        """
        if landmarks_68 is None or landmarks_68.shape[0] < 68:
            return None, None, None, False

        h, w = image_shape[:2]

        try:
            image_points = np.array([
                landmarks_68[30][:2], # Nose tip
                landmarks_68[8][:2],  # Chin
                landmarks_68[36][:2], # Left eye corner
                landmarks_68[45][:2], # Right eye corner
                landmarks_68[48][:2], # Left mouth corner
                landmarks_68[54][:2]  # Right mouth corner
            ], dtype=np.float64)

            return self._solve_pnp(image_points, (h, w))
        except Exception as e:
            logger.warning(f"68-point solvePnP pose estimation failed: {e}")
            return None, None, None, False

    def _solve_pnp(
        self,
        image_points: np.ndarray,
        image_size: Tuple[int, int]
    ) -> Tuple[float, float, float, bool]:
        h, w = image_size
        focal_length = float(w)
        center = (float(w) / 2.0, float(h) / 2.0)

        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float64)

        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        success, rotation_vec, _ = cv2.solvePnP(
            MODEL_POINTS_3D,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return 0.0, 0.0, 0.0, False

        rmat, _ = cv2.Rodrigues(rotation_vec)
        sy = np.sqrt(rmat[0, 0] * rmat[0, 0] + rmat[1, 0] * rmat[1, 0])

        if sy > 1e-6:
            pitch = np.degrees(np.arctan2(rmat[2, 1], rmat[2, 2]))
            yaw = np.degrees(np.arctan2(-rmat[2, 0], sy))
            roll = np.degrees(np.arctan2(rmat[1, 0], rmat[0, 0]))
        else:
            pitch = np.degrees(np.arctan2(-rmat[1, 2], rmat[1, 1]))
            yaw = np.degrees(np.arctan2(-rmat[2, 0], sy))
            roll = 0.0

        # Normalize angles to [-90, 90] principal range around 0
        def norm_angle(a: float) -> float:
            a = (a + 180.0) % 360.0 - 180.0
            if a > 90.0:
                a -= 180.0
            elif a < -90.0:
                a += 180.0
            return float(a)

        pitch = norm_angle(pitch)
        yaw = norm_angle(yaw)
        roll = norm_angle(roll)

        return float(yaw), float(pitch), float(roll), True
