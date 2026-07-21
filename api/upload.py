import uuid
import cv2
import asyncio
import numpy as np
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from pathlib import Path

from utils.config import UPLOAD_DIR, REQUIRE_CONSENT_FLAG
from pipeline.preprocessing import validate_image_and_detect_face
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
    try:
        from utils.image_processing import decode_and_orient_image
        image_bgr = await asyncio.to_thread(decode_and_orient_image, contents)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not decode image: {e}")

    report, faces = await asyncio.to_thread(validate_image_and_detect_face, image_bgr)

    if not report["passed"]:
        errors_list = report.get("errors", report.get("reasons", []))
        raise HTTPException(
            status_code=422,
            detail={
                "success": False,
                "stage": "quality_gate",
                "message": "Input image failed quality validation.",
                "errors": errors_list,
                "reasons": errors_list,
                "metrics": report.get("metrics", {})
            }
        )

    # Save original image
    await asyncio.to_thread(cv2.imwrite, str(dest_path), image_bgr)

    # Perform face alignment and crop, get alignment matrix M
    face = faces[0]
    aligned_face, M = await asyncio.to_thread(_detector.align_and_crop, image_bgr, face, output_size=1024)
    
    # Save aligned face crop
    aligned_dest_path = UPLOAD_DIR / f"{session_id}_aligned.png"
    await asyncio.to_thread(cv2.imwrite, str(aligned_dest_path), aligned_face)

    # Initialize Services
    from services.history_service import HistoryService
    from services.dataset_service import DatasetService
    
    dataset_svc = DatasetService.instance()
    history_svc = HistoryService.instance()
    
    # Generate new person ID for dataset grouping
    person_id = dataset_svc.get_next_person_id()
    
    # Register upload history
    metrics = report.get("metrics", {})
    quality_data = {
        "blur_score": metrics.get("blur_score", 0.0),
        "brightness": metrics.get("brightness", 0.0),
        "face_count": metrics.get("face_count", 1),
        "yaw_deg": metrics.get("yaw_deg", metrics.get("yaw", 0.0)),
        "pitch_deg": metrics.get("pitch_deg", metrics.get("pitch", 0.0)),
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
            "blur_score": metrics.get("blur_score", 0.0),
            "brightness": metrics.get("brightness", 0.0),
            "face_count": metrics.get("face_count", 1),
            "yaw_deg": metrics.get("yaw_deg", metrics.get("yaw", 0.0)),
            "pitch_deg": metrics.get("pitch_deg", metrics.get("pitch", 0.0)),
        },
        "message": "Image accepted and aligned. Ready for expression generation.",
    }
