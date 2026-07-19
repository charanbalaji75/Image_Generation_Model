"""
Builds the ControlNet conditioning image from face landmarks.
Kept separate from instantid.py so the conditioning style (keypoints vs. full
468-point mesh) can be swapped independently of identity extraction.
"""
import cv2
import numpy as np
from PIL import Image

from models.face_detector import FaceDetector


class FaceControlNetConditioner:
    def __init__(self, detector: FaceDetector):
        self.detector = detector

    def build_mesh_conditioning(self, image_bgr: np.ndarray, expression: str = "neutral") -> Image.Image:
        """Denser conditioning image using the 468-point MediaPipe mesh, modified for target expression."""
        landmarks = self.detector.detect_landmarks_mediapipe(image_bgr)
        canvas = np.zeros_like(image_bgr)

        if landmarks is None:
            return Image.fromarray(canvas[:, :, ::-1])

        if expression != "neutral":
            from utils.landmark_modifier import modify_landmarks
            landmarks = modify_landmarks(landmarks, expression)

        for (x, y) in landmarks.astype(int):
            cv2.circle(canvas, (x, y), 1, (0, 255, 0), -1)

        return Image.fromarray(canvas[:, :, ::-1])  # BGR -> RGB

    def build_keypoint_conditioning(self, image_bgr: np.ndarray, face, expression: str = "neutral") -> Image.Image:
        """Sparse 5-point conditioning, optionally modified for target expression."""
        canvas = self.detector.get_face_keypoint_image(image_bgr, face)
        return Image.fromarray(canvas[:, :, ::-1])
