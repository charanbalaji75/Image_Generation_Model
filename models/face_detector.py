"""
Face detection + alignment using FaceDetectionService singleton.
Wraps InsightFace ArcFace embeddings and MediaPipe FaceLandmarker.
"""
import cv2
import numpy as np
from typing import Tuple, Optional

from services.face_service import FaceDetectionService

class FaceDetector:
    def __init__(self):
        self._svc = FaceDetectionService.instance()

    def detect(self, image_bgr: np.ndarray) -> list:
        """Returns list of InsightFace face objects: .bbox, .kps, .embedding, .landmark_3d_68"""
        return self._svc.detect_faces(image_bgr)

    def detect_landmarks_mediapipe(self, image_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Returns 468-point 2D pixel coordinates landmark array (N, 2)."""
        lm = self._svc.detect_mediapipe_landmarks(image_bgr)
        if not lm:
            return None
        h, w = image_bgr.shape[:2]
        pts = np.array([(pt.x * w, pt.y * h) for pt in lm], dtype=np.float32)
        return pts

    def align_and_crop(
        self,
        image_bgr: np.ndarray,
        face: any,
        output_size: int = 1024
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Align face using similarity transform (affine alignment) based on 5 keypoints."""
        return self._svc.align_and_crop(image_bgr, face, output_size=output_size)

    def get_face_keypoint_image(self, image_bgr: np.ndarray, face) -> np.ndarray:
        """Draws the keypoint canvas InstantID's ControlNet expects."""
        canvas = np.zeros_like(image_bgr)
        kps = face.kps.astype(int)
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
        for i, (x, y) in enumerate(kps):
            cv2.circle(canvas, (x, y), 4, colors[i % len(colors)], -1)
        return canvas
