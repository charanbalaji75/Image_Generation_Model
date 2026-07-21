"""
Image Preprocessing and Quality Gate Pipeline.
Handles EXIF orientation decoding and face detection validation.
"""
import logging
import numpy as np

from utils.image_processing import decode_and_orient_image
from utils.quality_check import run_quality_gate
from services.face_service import FaceDetectionService

logger = logging.getLogger("expr_gen.preprocessing")

def validate_image_and_detect_face(image_bgr: np.ndarray) -> tuple[dict, list]:
    """
    Runs singleton face detection and quality gate validation.
    Returns a tuple: (validation_report_dict, detected_faces_list).
    """
    face_svc = FaceDetectionService.instance()
    faces = face_svc.detect_faces(image_bgr)
    
    report = run_quality_gate(image_bgr=image_bgr, faces=faces)
    return report.to_dict(), faces
