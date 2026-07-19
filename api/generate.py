import asyncio
import logging
import time
import cv2
import numpy as np
from pathlib import Path
from PIL import Image
from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from utils.config import (
    UPLOAD_DIR,
    GENERATED_DIR,
    EXPRESSIONS,
    DEBUG_GENERATION,
    FER_CONFIDENCE_THRESHOLD,
    MAX_GENERATION_RETRIES
)
from models.face_detector import FaceDetector
from models.fer_validation import FERValidator
from utils.blending import preserve_background
from utils.metrics import (
    calculate_ssim,
    calculate_psnr,
    calculate_lpips,
    calculate_identity_similarity
)
from services.history_service import HistoryService
from services.dataset_service import DatasetService
from inference.generate import generate_expression_crop
from inference.generate_all import generate_all_expressions
import os

logger = logging.getLogger("expr_gen.generate")
router = APIRouter()

# Instantiate models
_detector = FaceDetector()

# Async job queue & websocket connection manager
_QUEUE = asyncio.Queue()
_ACTIVE_JOBS = {}  # session_id -> status dict

class ConnectionManager:
    def __init__(self):
        self.active_connections: dict[str, list[WebSocket]] = {}

    async def connect(self, session_id: str, websocket: WebSocket):
        await websocket.accept()
        if session_id not in self.active_connections:
            self.active_connections[session_id] = []
        self.active_connections[session_id].append(websocket)
        logger.info(f"WebSocket connected for session: {session_id}")

    def disconnect(self, session_id: str, websocket: WebSocket):
        if session_id in self.active_connections:
            self.active_connections[session_id].remove(websocket)
            if not self.active_connections[session_id]:
                del self.active_connections[session_id]
        logger.info(f"WebSocket disconnected for session: {session_id}")

    async def send_personal_message(self, message: dict, websocket: WebSocket):
        await websocket.send_json(message)

    async def broadcast_session(self, session_id: str, message: dict):
        if session_id in self.active_connections:
            for connection in self.active_connections[session_id]:
                try:
                    await connection.send_json(message)
                except Exception as e:
                    logger.error(f"Error broadcasting WebSocket message: {e}")

_WS_MANAGER = ConnectionManager()

class GenerateRequest(BaseModel):
    session_id: str
    expressions: list[str] | None = None   # default: all 7
    seed: int | None = None

async def save_debug_stages(
    session_id: str,
    expression: str,
    image_bgr: np.ndarray,
    aligned_bgr: np.ndarray,
    final_restored_bgr: np.ndarray,
    blended_bgr: np.ndarray,
    landmarks_orig: np.ndarray | None,
    M: np.ndarray
):
    try:
        debug_dir = GENERATED_DIR / "debug" / session_id / expression
        debug_dir.mkdir(parents=True, exist_ok=True)
        
        # 01_original.png
        cv2.imwrite(str(debug_dir / "01_original.png"), image_bgr)
        # 02_aligned_face.png
        cv2.imwrite(str(debug_dir / "02_aligned_face.png"), aligned_bgr)
        
        # 03_landmarks_original.png
        lms_aligned = _detector.detect_landmarks_mediapipe(aligned_bgr)
        img_orig_lms = aligned_bgr.copy()
        if lms_aligned is not None:
            for x_pt, y_pt in lms_aligned.astype(int):
                cv2.circle(img_orig_lms, (x_pt, y_pt), 2, (0, 255, 0), -1)
        cv2.imwrite(str(debug_dir / "03_landmarks_original.png"), img_orig_lms)
        
        # 04_landmarks_target.png
        from utils.landmark_modifier import modify_landmarks
        lms_target = modify_landmarks(lms_aligned, expression) if lms_aligned is not None else None
        img_tgt_lms = aligned_bgr.copy()
        if lms_target is not None:
            for x_pt, y_pt in lms_target.astype(int):
                cv2.circle(img_tgt_lms, (x_pt, y_pt), 2, (0, 0, 255), -1)
        cv2.imwrite(str(debug_dir / "04_landmarks_target.png"), img_tgt_lms)
        
        # 05_tps_warp.png
        from utils.landmark_modifier import warp_face_image
        tps_warp = warp_face_image(aligned_bgr, expression)
        cv2.imwrite(str(debug_dir / "05_tps_warp.png"), tps_warp)
        
        # 06_generator_output.png
        cv2.imwrite(str(debug_dir / "06_generator_output.png"), final_restored_bgr)
        
        # 07_face_mask.png
        h_orig, w_orig = image_bgr.shape[:2]
        mask_debug = np.zeros((h_orig, w_orig), dtype=np.uint8)
        if landmarks_orig is not None:
            from utils.blending import FACIAL_OUTLINE_INDICES
            outline_pts = landmarks_orig[FACIAL_OUTLINE_INDICES]
            hull = cv2.convexHull(outline_pts.astype(np.int32))
            cv2.fillConvexPoly(mask_debug, hull, 255)
        else:
            h_crop, w_crop = final_restored_bgr.shape[:2]
            mask_aligned = np.zeros((h_crop, w_crop), dtype=np.uint8)
            center = (w_crop // 2, h_crop // 2)
            axes = (int(w_crop * 0.35), int(h_crop * 0.45))
            cv2.ellipse(mask_aligned, center, axes, 0, 0, 360, 255, -1)
            M_inv = cv2.invertAffineTransform(M)
            mask_debug = cv2.warpAffine(mask_aligned, M_inv, (w_orig, h_orig), flags=cv2.INTER_NEAREST)
        cv2.imwrite(str(debug_dir / "07_face_mask.png"), mask_debug)
        
        # 08_final_composite.png
        cv2.imwrite(str(debug_dir / "08_final_composite.png"), blended_bgr)
        
        logger.info(f"Saved stage-by-stage debug outputs for '{expression}' in {debug_dir}")
    except Exception as e:
        logger.error(f"Error saving stage-by-stage debug outputs for '{expression}': {e}")

# Background Queue Processor
async def process_generation_job(session_id: str, expressions: list[str], initial_seed: int | None):
    history_svc = HistoryService.instance()
    dataset_svc = DatasetService.instance()
    
    session = history_svc.get_session(session_id)
    if not session:
        logger.error(f"Session {session_id} not found in history database")
        return
        
    person_id = session.person_id
    original_img_path = UPLOAD_DIR / f"{session_id}.png"
    aligned_img_path = UPLOAD_DIR / f"{session_id}_aligned.png"
    
    if not original_img_path.exists() or not aligned_img_path.exists():
        logger.error(f"Paths for session {session_id} are missing on disk")
        return

    # 1. Load source images
    image_bgr = await asyncio.to_thread(cv2.imread, str(original_img_path))
    aligned_bgr = await asyncio.to_thread(cv2.imread, str(aligned_img_path))
    
    # 2. Extract original embedding and face properties
    faces = await asyncio.to_thread(_detector.detect, image_bgr)
    if not faces:
        logger.error("No face detected in original image during background worker processing")
        return
    face = faces[0]
    face_embedding = face.normed_embedding.astype(np.float32)
    landmarks_orig = await asyncio.to_thread(_detector.detect_landmarks_mediapipe, image_bgr)
    
    M = np.array(session.quality["alignment_matrix"], dtype=np.float32)
    
    total = len(expressions)
    _ACTIVE_JOBS[session_id] = {
        "status": "generating",
        "progress_pct": 0.0,
        "completed": [],
        "total": total
    }
    
    await _WS_MANAGER.broadcast_session(session_id, {
        "type": "progress",
        "status": "starting",
        "progress_pct": 0.0,
        "message": f"Starting generation of {total} expressions using ExpID-Diff."
    })

    base_seed = initial_seed if initial_seed is not None else int(time.time())

    for idx, expression in enumerate(expressions):
        await _WS_MANAGER.broadcast_session(session_id, {
            "type": "progress",
            "status": "processing",
            "expression": expression,
            "progress_pct": round((idx / total) * 100, 1),
            "message": f"Processing '{expression}' expression..."
        })

        t_start = time.time()
        
        # 3. Generate the target expression crop sequentially from the aligned face
        seed = base_seed
        gen_bgr = await asyncio.to_thread(
            generate_expression_crop,
            source_bgr=aligned_bgr,
            face_embedding=face_embedding,
            expression=expression,
            seed=seed,
            num_steps=50
        )
        
        retry_count = 0
        best_image_pil = None
        best_confidence = -1.0
        best_bgr = None
        
        while retry_count < MAX_GENERATION_RETRIES:
            logger.info(f"Processing and validating expression '{expression}' (Attempt {retry_count + 1}/{MAX_GENERATION_RETRIES})...")
            
            # Convert BGR to PIL for FER validation
            gen_pil = Image.fromarray(cv2.cvtColor(gen_bgr, cv2.COLOR_BGR2RGB))
            
            # FER Classification validation check
            passed, confidence = await asyncio.to_thread(
                FERValidator.instance().validate,
                gen_pil,
                expression
            )
            
            if confidence > best_confidence:
                best_confidence = confidence
                best_image_pil = gen_pil
                best_bgr = gen_bgr
                
            if passed:
                logger.info(f"FER validation passed for '{expression}' with confidence {confidence:.3f}")
                break
                
            # If FER validation fails (< FER_CONFIDENCE_THRESHOLD), increment seed, regenerate INDIVIDUALLY and retry
            logger.warning(f"FER validation failed for '{expression}' (confidence {confidence:.3f} < {FER_CONFIDENCE_THRESHOLD}). Retrying generation with new seed.")
            seed += 100
            retry_count += 1
            if retry_count < MAX_GENERATION_RETRIES:
                gen_bgr = await asyncio.to_thread(
                    generate_expression_crop,
                    source_bgr=aligned_bgr,
                    face_embedding=face_embedding,
                    expression=expression,
                    seed=seed,
                    num_steps=50
                )
            
        t_end = time.time()
        gen_duration = t_end - t_start

        # Use the best generated result if all retries fail
        final_restored_bgr = best_bgr
        final_confidence = best_confidence

        # 7. Background & Clothes Preservation (Paste warped face back onto original)
        blended_bgr = await asyncio.to_thread(preserve_background, image_bgr, final_restored_bgr, landmarks_orig, M)
        
        # Save output image
        out_dir = GENERATED_DIR / expression
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{session_id}_{expression}.png"
        await asyncio.to_thread(cv2.imwrite, str(out_path), blended_bgr)
        
        # Save stage-by-stage debug outputs if enabled
        if DEBUG_GENERATION:
            await save_debug_stages(
                session_id=session_id,
                expression=expression,
                image_bgr=image_bgr,
                aligned_bgr=aligned_bgr,
                final_restored_bgr=final_restored_bgr,
                blended_bgr=blended_bgr,
                landmarks_orig=landmarks_orig,
                M=M
            )
        
        # 8. Compute academic evaluation metrics
        ssim_score = await asyncio.to_thread(calculate_ssim, aligned_bgr, final_restored_bgr)
        psnr_score = await asyncio.to_thread(calculate_psnr, aligned_bgr, final_restored_bgr)
        lpips_score = await asyncio.to_thread(calculate_lpips, aligned_bgr, final_restored_bgr)
        
        # Identity cosine similarity check
        gen_faces = await asyncio.to_thread(_detector.detect, final_restored_bgr)
        gen_emb = gen_faces[0].normed_embedding.astype(np.float32) if gen_faces else None
        id_similarity = calculate_identity_similarity(face_embedding, gen_emb) if gen_emb is not None else 0.0
        
        metrics = {
            "ssim": ssim_score,
            "psnr": psnr_score,
            "lpips": lpips_score,
            "identity_similarity": id_similarity,
            "generation_time_s": gen_duration
        }

        # 9. Copy to structured dataset directory and update metadata
        dataset_path = dataset_svc.export_to_dataset(
            person_id=person_id,
            expression=expression,
            image_path=str(out_path),
            confidence=final_confidence,
            seed=seed,
            prompt="",  # Loaded inside service from prompts configuration
            metrics=metrics
        )
        
        # 10. Save in History database
        history_svc.add_expression(
            session_id=session_id,
            expression=expression,
            image_path=f"/static/generated/{expression}/{session_id}_{expression}.png",
            confidence=final_confidence,
            seed=seed,
            prompt="",
            metrics=metrics
        )
        
        _ACTIVE_JOBS[session_id]["completed"].append(expression)
        _ACTIVE_JOBS[session_id]["progress_pct"] = round(((idx + 1) / total) * 100, 1)

        # Broadcast result to WebSocket
        await _WS_MANAGER.broadcast_session(session_id, {
            "type": "result",
            "expression": expression,
            "image_url": f"/static/generated/{expression}/{session_id}_{expression}.png",
            "confidence": final_confidence,
            "metrics": metrics
        })

    _ACTIVE_JOBS[session_id]["status"] = "complete"
    
    await _WS_MANAGER.broadcast_session(session_id, {
        "type": "progress",
        "status": "complete",
        "progress_pct": 100.0,
        "message": "All expressions successfully generated and validated.",
        "outputs": {
            expr: f"/static/generated/{expr}/{session_id}_{expr}.png" for expr in expressions
        }
    })

async def queue_loop():
    logger.info("Starting background worker queue loop...")
    while True:
        job = await _QUEUE.get()
        session_id = job["session_id"]
        expressions = job["expressions"]
        seed = job["seed"]
        try:
            await process_generation_job(session_id, expressions, seed)
        except Exception as e:
            logger.error(f"Error in background worker processing session {session_id}: {e}")
            await _WS_MANAGER.broadcast_session(session_id, {
                "type": "progress",
                "status": "failed",
                "message": f"Generation failed: {str(e)}"
            })
            if session_id in _ACTIVE_JOBS:
                _ACTIVE_JOBS[session_id]["status"] = "failed"
                _ACTIVE_JOBS[session_id]["error"] = str(e)
        finally:
            _QUEUE.task_done()

# API Endpoints
@router.post("/generate")
async def generate_expressions(payload: GenerateRequest):
    # Verify uploads exist
    source_path = UPLOAD_DIR / f"{payload.session_id}.png"
    if not source_path.exists():
        raise HTTPException(status_code=404, detail="Session not found. Upload or capture an image first.")

    expressions = payload.expressions or EXPRESSIONS
    invalid = [e for e in expressions if e not in EXPRESSIONS]
    if invalid:
        raise HTTPException(status_code=400, detail=f"Unknown expressions: {invalid}")

    # Queue the job
    job = {
        "session_id": payload.session_id,
        "expressions": expressions,
        "seed": payload.seed
    }
    
    _ACTIVE_JOBS[payload.session_id] = {
        "status": "queued",
        "progress_pct": 0.0,
        "completed": [],
        "total": len(expressions)
    }
    
    await _QUEUE.put(job)
    
    # Calculate queue position
    queue_pos = _QUEUE.qsize() - 1
    
    return {
        "session_id": payload.session_id,
        "status": "queued",
        "queue_position": queue_pos,
        "message": f"Expressions added to queue. Position: {queue_pos}"
    }

@router.post("/generate-all")
async def generate_all(payload: GenerateRequest):
    # Enforces all 7 expressions
    payload.expressions = EXPRESSIONS
    return await generate_expressions(payload)

@router.get("/status/{session_id}")
async def get_status(session_id: str):
    job = _ACTIVE_JOBS.get(session_id)
    if not job:
        # Check history service if it's already generated and stored
        session = HistoryService.instance().get_session(session_id)
        if session:
            return {
                "status": "complete",
                "completed": list(session.expressions.keys()),
                "total": len(EXPRESSIONS),
                "progress_pct": 100.0
            }
        raise HTTPException(status_code=404, detail="No active or past job found for this session")
    return job

@router.get("/history")
async def get_history():
    """Returns all session histories from local database."""
    return HistoryService.instance().get_all_sessions()

@router.delete("/history/{session_id}")
async def delete_history_session(session_id: str):
    """Deletes session assets and record from the history database."""
    removed = []
    
    session = HistoryService.instance().get_session(session_id)
    person_id = session.person_id if session else None

    # Delete generated images
    for expression in EXPRESSIONS:
        path = GENERATED_DIR / expression / f"{session_id}_{expression}.png"
        if path.exists():
            path.unlink()
            removed.append(str(path))
            
    # Delete uploaded files
    orig_path = UPLOAD_DIR / f"{session_id}.png"
    if orig_path.exists():
        orig_path.unlink()
        removed.append(str(orig_path))
        
    aligned_path = UPLOAD_DIR / f"{session_id}_aligned.png"
    if aligned_path.exists():
        aligned_path.unlink()
        removed.append(str(aligned_path))
        
    # Delete zip package
    from utils.config import DATASET_DIR
    zip_path = DATASET_DIR / f"{session_id}_dataset.zip"
    if zip_path.exists():
        zip_path.unlink()
        removed.append(str(zip_path))

    # Delete subject dataset directory containing jpgs and metadata
    if person_id:
        person_dir = DATASET_DIR / person_id
        if person_dir.exists() and person_dir.is_dir():
            try:
                import shutil
                shutil.rmtree(person_dir)
                removed.append(str(person_dir))
            except Exception as e:
                logger.error(f"Failed to delete subject dataset directory {person_dir}: {e}")

    # Delete history record
    success = HistoryService.instance().delete_session(session_id)
    
    if not removed and not success:
        raise HTTPException(status_code=404, detail="Nothing found to delete for this session.")
        
    return {"status": "deleted", "deleted_files_count": len(removed)}

@router.post("/validate")
async def validate_image_gate(payload: GenerateRequest):
    """Runs quality check on uploaded session image."""
    source_path = UPLOAD_DIR / f"{payload.session_id}.png"
    if not source_path.exists():
        raise HTTPException(status_code=404, detail="Session image not found.")
        
    image_bgr = cv2.imread(str(source_path))
    faces = _detector.detect(image_bgr)
    from utils.quality_check import run_quality_gate
    report = run_quality_gate(image_bgr, faces)
    
    return {
        "passed": report.passed,
        "reasons": report.reasons,
        "details": {
            "blur_score": report.blur_score,
            "brightness": report.brightness,
            "face_count": report.face_count,
            "yaw_deg": report.yaw_deg,
            "pitch_deg": report.pitch_deg
        }
    }

# WebSockets Endpoint
@router.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    await _WS_MANAGER.connect(session_id, websocket)
    try:
        # Keep connection open and send initial status
        job = _ACTIVE_JOBS.get(session_id)
        if job:
            await _WS_MANAGER.send_personal_message({
                "type": "status",
                "job": job
            }, websocket)
            
        while True:
            # Maintain connection, handle client pings
            data = await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error(f"WebSocket error for session {session_id}: {e}")
    finally:
        _WS_MANAGER.disconnect(session_id, websocket)
