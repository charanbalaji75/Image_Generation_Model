import base64
import uuid
import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from utils.config import UPLOAD_DIR, REQUIRE_CONSENT_FLAG
from utils.quality_check import run_quality_gate
from models.face_detector import FaceDetector

router = APIRouter()
_detector = FaceDetector()


class CaptureRequest(BaseModel):
    image_base64: str          # data URL or raw base64 PNG/JPEG from the browser webcam
    consent_confirmed: bool


@router.post("/capture")
async def capture_image(payload: CaptureRequest):
    if REQUIRE_CONSENT_FLAG and not payload.consent_confirmed:
        raise HTTPException(
            status_code=403,
            detail="Consent confirmation required before processing a webcam capture.",
        )

    raw = payload.image_base64.split(",")[-1]
    try:
        img_bytes = base64.b64decode(raw)
        from utils.image_processing import decode_and_orient_image
        image_bgr = decode_and_orient_image(img_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not decode captured image: {e}")

    faces = _detector.detect(image_bgr)
    report = run_quality_gate(image_bgr, faces)

    if not report.passed:
        errors_list = report.reasons
        raise HTTPException(
            status_code=422,
            detail={
                "success": False,
                "stage": "quality_gate",
                "message": "Webcam capture failed quality validation.",
                "errors": errors_list,
                "reasons": errors_list,
                "metrics": report.to_dict()["metrics"]
            }
        )

    session_id = str(uuid.uuid4())
    dest_path = UPLOAD_DIR / f"{session_id}.png"
    
    # Save original image
    cv2.imwrite(str(dest_path), image_bgr)

    # Perform face alignment and crop, get alignment matrix M
    face = faces[0]
    aligned_face, M = _detector.align_and_crop(image_bgr, face, output_size=1024)
    
    # Save aligned face crop
    aligned_dest_path = UPLOAD_DIR / f"{session_id}_aligned.png"
    cv2.imwrite(str(aligned_dest_path), aligned_face)

    # Initialize Services
    from services.history_service import HistoryService
    from services.dataset_service import DatasetService
    
    dataset_svc = DatasetService.instance()
    history_svc = HistoryService.instance()
    
    # Generate new person ID for dataset grouping
    person_id = dataset_svc.get_next_person_id()
    
    # Register upload history
    quality_data = {
        "blur_score": report.blur_score,
        "brightness": report.brightness,
        "face_count": report.face_count,
        "yaw_deg": report.yaw_deg,
        "pitch_deg": report.pitch_deg,
        "alignment_matrix": M.tolist()
    }
    
    history_svc.add_session(
        session_id=session_id,
        person_id=person_id,
        original_image_path=f"/static/uploads/{session_id}.png",
        quality_data=quality_data
    )

    return {
        "session_id": session_id,
        "person_id": person_id,
        "quality": {
            "blur_score": report.blur_score,
            "brightness": report.brightness,
            "face_count": report.face_count,
            "yaw_deg": report.yaw_deg,
            "pitch_deg": report.pitch_deg,
        },
        "message": "Capture accepted and aligned. Ready for expression generation.",
    }
