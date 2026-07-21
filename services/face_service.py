"""
Face Detection and Landmarking Singleton Service.
Wraps InsightFace FaceAnalysis and MediaPipe FaceLandmarker once per application lifecycle.
"""
import os
import cv2
import threading
import urllib.request
import numpy as np
from pathlib import Path
import logging
from typing import List, Tuple, Any, Optional

from insightface.app import FaceAnalysis
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks import python

from config.settings import DEVICE

logger = logging.getLogger("expr_gen.face_service")

# Standard facial landmark reference coordinates for 5-point face alignment (112x112 default)
ARC_FACE_LANDMARKS = np.array([
    [38.2946, 51.6963],  # left eye
    [73.5318, 51.5014],  # right eye
    [56.0252, 71.7366],  # nose tip
    [41.5493, 92.3655],  # left mouth corner
    [70.7299, 92.2041]   # right mouth corner
], dtype=np.float32)


class FaceDetectionService:
    _instance = None
    _lock = threading.Lock()

    def __init__(self):
        self._insightface_app = None
        self._mp_landmarker = None

    @classmethod
    def instance(cls) -> "FaceDetectionService":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def get_insightface_app(self) -> FaceAnalysis:
        if self._insightface_app is not None:
            return self._insightface_app

        with self._lock:
            if self._insightface_app is not None:
                return self._insightface_app

            try:
                import onnxruntime
                avail = onnxruntime.get_available_providers()
                has_cuda = "CUDAExecutionProvider" in avail
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if has_cuda else ["CPUExecutionProvider"]
                ctx_id = 0 if has_cuda else -1

                logger.info("Initializing singleton InsightFace FaceAnalysis (antelopev2)...")
                app = FaceAnalysis(name="antelopev2", providers=providers)
                app.prepare(ctx_id=ctx_id, det_size=(640, 640))
                self._insightface_app = app
                return self._insightface_app
            except Exception as e:
                logger.error(f"Failed to initialize InsightFace FaceAnalysis: {e}")
                raise e

    def get_mediapipe_landmarker(self) -> vision.FaceLandmarker:
        if self._mp_landmarker is not None:
            return self._mp_landmarker

        with self._lock:
            if self._mp_landmarker is not None:
                return self._mp_landmarker

            try:
                model_path = Path("models/face_landmarker.task")
                if not model_path.exists():
                    model_path.parent.mkdir(parents=True, exist_ok=True)
                    url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
                    logger.info("Downloading MediaPipe face landmarker model task...")
                    urllib.request.urlretrieve(url, str(model_path))

                base_options = python.BaseOptions(model_asset_path=str(model_path))
                options = vision.FaceLandmarkerOptions(
                    base_options=base_options,
                    running_mode=vision.RunningMode.IMAGE,
                    num_faces=5,
                    min_face_detection_confidence=0.5,
                    min_face_presence_confidence=0.5,
                )
                self._mp_landmarker = vision.FaceLandmarker.create_from_options(options)
                return self._mp_landmarker
            except Exception as e:
                logger.error(f"Failed to initialize MediaPipe FaceLandmarker: {e}")
                raise e

    def detect_faces(self, image_bgr: np.ndarray) -> list:
        """
        Detects face objects using InsightFace.
        Scales high-resolution inputs down to max 1024px for fast processing,
        then scales bounding boxes and keypoints back to original space.
        """
        app = self.get_insightface_app()
        h, w = image_bgr.shape[:2]
        max_dim = max(h, w)
        if max_dim > 1024:
            scale = 1024.0 / max_dim
            w_det, h_det = int(w * scale), int(h * scale)
            det_img = cv2.resize(image_bgr, (w_det, h_det), interpolation=cv2.INTER_AREA)
        else:
            scale = 1.0
            det_img = image_bgr

        faces = app.get(det_img)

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

    def detect_mediapipe_landmarks(self, image_bgr: np.ndarray) -> Optional[list]:
        """Returns 468 3D landmarks for the primary face using MediaPipe FaceLandmarker."""
        landmarker = self.get_mediapipe_landmarker()
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        result = landmarker.detect(mp_image)
        if result and result.face_landmarks and len(result.face_landmarks) > 0:
            return result.face_landmarks[0]
        return None

    def align_and_crop(
        self,
        image_bgr: np.ndarray,
        face: Any,
        output_size: int = 1024
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Performs 5-point face alignment and cropping to output_size x output_size.
        
        Returns:
            (aligned_crop_bgr, M_affine_matrix_2x3)
        """
        src_pts = face.kps.astype(np.float32)
        ref_pts = ARC_FACE_LANDMARKS.copy()
        
        # Scale reference landmarks to desired output size
        ref_pts = ref_pts * (output_size / 112.0)
        
        # Estimate partial affine transform (rotation, scale, translation)
        M, _ = cv2.estimateAffinePartial2D(src_pts, ref_pts)
        if M is None:
            M = cv2.getRotationMatrix2D((image_bgr.shape[1] / 2, image_bgr.shape[0] / 2), 0, 1.0)

        aligned = cv2.warpAffine(
            image_bgr,
            M,
            (output_size, output_size),
            flags=cv2.INTER_LANCZOS4,
            borderValue=(255, 255, 255)
        )
        return aligned, M
