"""
Face detection + alignment using InsightFace (for embeddings/landmarks used by
InstantID and IP-Adapter FaceID) with MediaPipe as a lightweight cross-check.
"""
import cv2
import numpy as np
import urllib.request
from pathlib import Path

try:
    import absl.logging
    absl.logging.set_verbosity(absl.logging.ERROR)
except Exception:
    pass

import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks import python
from insightface.app import FaceAnalysis

from utils.config import DEVICE


class FaceDetector:
    def __init__(self):
        model_path = Path("models/face_landmarker.task")
        if not model_path.exists():
            model_path.parent.mkdir(parents=True, exist_ok=True)
            url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
            urllib.request.urlretrieve(url, str(model_path))

        base_options = python.BaseOptions(model_asset_path=str(model_path))
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_faces=5,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
        )
        self._mp_face_mesh = vision.FaceLandmarker.create_from_options(options)

    @property
    def app(self):
        from models.model_manager import ModelManager
        return ModelManager.instance().load_face_analysis()

    def detect(self, image_bgr: np.ndarray):
        """Returns list of InsightFace face objects: .bbox, .kps, .embedding, .landmark_3d_68"""
        h, w = image_bgr.shape[:2]
        max_dim = max(h, w)
        if max_dim > 1024:
            scale = 1024.0 / max_dim
            w_det, h_det = int(w * scale), int(h * scale)
            det_img = cv2.resize(image_bgr, (w_det, h_det), interpolation=cv2.INTER_AREA)
        else:
            scale = 1.0
            det_img = image_bgr

        faces = self.app.get(det_img)

        if scale != 1.0:
            for face in faces:
                if hasattr(face, "bbox") and face.bbox is not None:
                    face.bbox = face.bbox / scale
                if hasattr(face, "kps") and face.kps is not None:
                    face.kps = face.kps / scale
                if hasattr(face, "landmark_3d_68") and face.landmark_3d_68 is not None:
                    face.landmark_3d_68 = face.landmark_3d_68 / scale
                if hasattr(face, "landmark_2d_106") and face.landmark_2d_106 is not None:
                    face.landmark_2d_106 = face.landmark_2d_106 / scale

        return faces

    def detect_landmarks_mediapipe(self, image_bgr: np.ndarray):
        """Secondary landmark pass (468-point mesh), useful for ControlNet face conditioning."""
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        results = self._mp_face_mesh.detect(mp_image)
        if not results.face_landmarks:
            return None
        h, w = image_bgr.shape[:2]
        landmarks = results.face_landmarks[0]
        pts = np.array([(lm.x * w, lm.y * h) for lm in landmarks])
        return pts

    def align_and_crop(self, image_bgr: np.ndarray, face, output_size: int = 1024) -> tuple[np.ndarray, np.ndarray]:
        """Align face using similarity transform (affine alignment) based on 5 keypoints."""
        src = face.kps.astype(np.float32)
        dst_112 = np.array([
            [30.2946, 51.6963],  # left eye
            [65.5318, 51.5014],  # right eye
            [48.0252, 71.7366],  # nose
            [33.5493, 92.3655],  # left mouth corner
            [62.7299, 92.2041]   # right mouth corner
        ], dtype=np.float32)
        
        # Scale template coordinates: face occupies ~40% of the image size
        scale = (output_size * 0.40) / 35.2372
        x_offset = (output_size / 2.0) - (48.0252 * scale)
        y_offset = (output_size * 0.45) - (71.7366 * scale)
        
        dst = dst_112 * scale
        dst[:, 0] += x_offset
        dst[:, 1] += y_offset
        
        M, _ = cv2.estimateAffinePartial2D(src, dst)
        if M is None:
            M = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
            
        aligned = cv2.warpAffine(image_bgr, M, (output_size, output_size), borderValue=(255, 255, 255))
        return aligned, M

    def get_face_keypoint_image(self, image_bgr: np.ndarray, face) -> np.ndarray:
        """Draws the 5-point (or 68-point) keypoint skeleton InstantID's ControlNet expects."""
        canvas = np.zeros_like(image_bgr)
        kps = face.kps.astype(int)
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
        for i, (x, y) in enumerate(kps):
            cv2.circle(canvas, (x, y), 4, colors[i % len(colors)], -1)
        return canvas
