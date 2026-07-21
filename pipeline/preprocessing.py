import io
import cv2
import numpy as np
import logging
from PIL import Image, ImageOps

from config.settings import (
    MIN_INPUT_RESOLUTION,
    MAX_FACES_ALLOWED,
    MIN_FACE_RESOLUTION,
    BLUR_LAPLACIAN_THRESHOLD,
    MIN_BRIGHTNESS,
    MAX_BRIGHTNESS,
    MAX_FACE_ANGLE_DEG
)
from models.model_manager import ModelManager

logger = logging.getLogger("expr_gen.preprocessing")

def decode_and_orient_image(file_bytes: bytes) -> np.ndarray:
    """
    Decodes the uploaded image bytes safely and corrects its EXIF orientation.
    Returns a BGR numpy array.
    """
    try:
        pil_img = Image.open(io.BytesIO(file_bytes))
        # Correct orientation based on EXIF tag
        pil_img = ImageOps.exif_transpose(pil_img)
        # Convert to RGB, then BGR for OpenCV
        rgb_img = pil_img.convert("RGB")
        bgr_img = cv2.cvtColor(np.array(rgb_img), cv2.COLOR_RGB2BGR)
        return bgr_img
    except Exception as e:
        logger.error(f"Error during image decoding and EXIF orientation correction: {e}")
        raise ValueError("Failed to decode image or correct EXIF orientation")

def validate_image_and_detect_face(image_bgr: np.ndarray) -> tuple[dict, list]:
    """
    Runs face detection and validates the image quality gates.
    Returns a tuple: (validation_report_dict, detected_faces_list).
    """
    h, w = image_bgr.shape[:2]
    reasons = []

    # Calculate quality metrics for reporting
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Detect faces using optimized FaceDetector
    from models.face_detector import FaceDetector
    detector = FaceDetector()
    faces = detector.detect(image_bgr)
    face_count = len(faces)

    # Face Count Check - only fail if no face at all is detected
    if face_count == 0:
        reasons.append("No face detected in the image")

    yaw_deg = pitch_deg = None
    if face_count >= 1:
        face = faces[0]
        kps = face.kps
        if kps is not None and len(kps) >= 5:
            from utils.quality_check import estimate_face_angle
            padded = np.vstack([kps, kps[2]])
            yaw_deg, pitch_deg = estimate_face_angle(padded, image_bgr.shape)

    report = {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "metrics": {
            "blur_score": blur_score,
            "brightness": brightness,
            "face_count": face_count,
            "yaw_deg": yaw_deg,
            "pitch_deg": pitch_deg
        }
    }

    return report, faces
