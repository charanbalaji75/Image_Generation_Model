import uuid
import cv2
import numpy as np
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from pathlib import Path

from utils.config import UPLOAD_DIR, REQUIRE_CONSENT_FLAG
from utils.quality_check import run_quality_gate
from models.face_detector import FaceDetector

router = APIRouter()
_detector = FaceDetector()


@router.post("/upload")
async def upload_image(
    file: UploadFile = File(...),
    consent_confirmed: bool = Form(...),
):
    """
    consent_confirmed must be explicitly set true by the client: the uploader
    is confirming this is their own photo, or they have the subject's consent
    to generate synthetic expression images from it.
    """
    if REQUIRE_CONSENT_FLAG and not consent_confirmed:
        raise HTTPException(
            status_code=403,
            detail="Consent confirmation required: you must own this photo or have the "
                   "subject's explicit consent to generate synthetic images from it.",
        )

    if file.content_type not in ("image/jpeg", "image/png", "image/webp"):
        raise HTTPException(status_code=400, detail="Unsupported file type")

    session_id = str(uuid.uuid4())
    dest_path: Path = UPLOAD_DIR / f"{session_id}.png"

    contents = await file.read()
    npbuf = np.frombuffer(contents, np.uint8)
    image_bgr = cv2.imdecode(npbuf, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode image")

    faces = _detector.detect(image_bgr)
    report = run_quality_gate(image_bgr, faces)

    if not report.passed:
        raise HTTPException(status_code=422, detail={"reasons": report.reasons})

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
        "message": "Image accepted and aligned. Ready for expression generation.",
    }
