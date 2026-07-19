"""
InstantID identity extraction: turns an aligned face crop into the embedding +
keypoint conditioning image consumed by the SDXL/ControlNet/IP-Adapter pipeline.
"""
import numpy as np
from PIL import Image

from models.face_detector import FaceDetector


class InstantIDExtractor:
    def __init__(self, detector: FaceDetector):
        self.detector = detector

    def extract(self, image_bgr: np.ndarray):
        """
        Returns (embedding, control_image, primary_face) for the largest detected face.
        Raises ValueError if no face is found.
        """
        faces = self.detector.detect(image_bgr)
        if not faces:
            raise ValueError("No face detected for identity extraction")

        # Pick the largest face by bbox area (in case upstream quality gate allowed >1)
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))

        embedding = face.normed_embedding.astype(np.float32)  # 512-d ArcFace embedding
        keypoint_canvas = self.detector.get_face_keypoint_image(image_bgr, face)
        control_image = Image.fromarray(keypoint_canvas[:, :, ::-1])  # BGR -> RGB

        return embedding, control_image, face
