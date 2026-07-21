import asyncio
import logging
import time
import traceback
import cv2
import numpy as np
from pathlib import Path
from PIL import Image
from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from config.settings import (
    UPLOAD_DIR,
    GENERATED_DIR,
    EXPRESSIONS,
    DEBUG_GENERATION
)
from models.model_manager import ModelManager
from pipeline.preprocessing import validate_image_and_detect_face
from pipeline.retry_manager import generate_with_retry
from pipeline.postprocessing import blend_face_to_original
from services.history_service import HistoryService
from services.dataset_service import DatasetService

logger = logging.getLogger("expr_gen.generate")
router = APIRouter()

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
    """
    Saves debug stages. Since we do not use TPS warping in the production path,
    we skip warp-specific details but write key inputs/outputs to prevent breaking any UI logs.
    """
    try:
        debug_dir = GENERATED_DIR / "debug" / session_id / expression
        debug_dir.mkdir(parents=True, exist_ok=True)
        
        # 01_original.png
        cv2.imwrite(str(debug_dir / "01_original.png"), image_bgr)
        # 02_aligned_face.png
        cv2.imwrite(str(debug_dir / "02_aligned_face.png"), aligned_bgr)
        
        # Write dummy/placeholder landmarks target to align with original schema
        img_orig_lms = aligned_bgr.copy()
        cv2.imwrite(str(debug_dir / "03_landmarks_original.png"), img_orig_lms)
        cv2.imwrite(str(debug_dir / "04_landmarks_target.png"), img_orig_lms)
        cv2.imwrite(str(debug_dir / "05_tps_warp.png"), aligned_bgr)
        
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
    logger.info(f"[JOB START] Processing generation job for session: {session_id}")
    history_svc = HistoryService.instance()
    dataset_svc = DatasetService.instance()
    
    session = history_svc.get_session(session_id)
    original_img_path = UPLOAD_DIR / f"{session_id}.png"
    
    if not original_img_path.exists():
        logger.error(f"[JOB ERROR] Source image path for session {session_id} is missing on disk: {original_img_path}")
        return

    logger.info(f"[JOB] Loading source image from: {original_img_path}")
    # 1. Load source image
    image_bgr = await asyncio.to_thread(cv2.imread, str(original_img_path))
    if image_bgr is None:
        logger.error(f"[JOB ERROR] Could not read source image for session {session_id}")
        return
    logger.info(f"[JOB] Source image loaded OK, shape={image_bgr.shape}")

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
        "progress_pct": 2.0,
        "message": "Loading SDXL Base + InstantID models into GPU memory (please wait)..."
    })

    # 2. Detect faces using FaceDetectionService
    from services.face_service import FaceDetectionService
    face_svc = FaceDetectionService.instance()
    faces = await asyncio.to_thread(face_svc.detect_faces, image_bgr)
    
    if not faces or len(faces) == 0:
        logger.error("No face detected in original image during background worker processing")
        _ACTIVE_JOBS[session_id]["status"] = "failed"
        _ACTIVE_JOBS[session_id]["error"] = "No face detected"
        await _WS_MANAGER.broadcast_session(session_id, {
            "type": "progress",
            "status": "failed",
            "message": "No face detected in source image."
        })
        return

    # 3. Delegate to ExpressionGenerationService
    from services.generation_service import ExpressionGenerationService
    gen_svc = ExpressionGenerationService.instance()
    base_seed = initial_seed if initial_seed is not None else int(time.time())
    loop = asyncio.get_running_loop()

    def sync_progress(curr_idx, total_count, expr_name):
        _ACTIVE_JOBS[session_id]["progress_pct"] = round((curr_idx / total_count) * 100, 1)
        asyncio.run_coroutine_threadsafe(
            _WS_MANAGER.broadcast_session(session_id, {
                "type": "progress",
                "status": "processing",
                "expression": expr_name.lower(),
                "progress_pct": round((curr_idx / total_count) * 100, 1),
                "message": f"Generating {curr_idx}/{total_count}: {expr_name}..."
            }),
            loop
        )

    res_data = await asyncio.to_thread(
        gen_svc.generate_all_expressions,
        image_bgr=image_bgr,
        faces=faces,
        session_id=session_id,
        base_seed=base_seed,
        progress_callback=sync_progress
    )

    # 4. Save history records for all generated expressions
    person_id = session.person_id if session else dataset_svc.get_next_person_id()

    for expr, res in res_data["results"].items():
        sim_score = res["identity_similarity"]
        conf_score = res.get("confidence", sim_score)
        img_url = res["path"]

        # Record in history and dataset services
        history_svc.add_expression(
            session_id=session_id,
            expression=expr,
            image_path=img_url,
            confidence=conf_score,
            seed=base_seed,
            prompt="",
            metrics={"identity_similarity": sim_score}
        )

        dataset_svc.export_to_dataset(
            person_id=person_id,
            expression=expr,
            image_path=res["local_path"],
            confidence=conf_score,
            seed=base_seed,
            prompt="",
            metrics={"identity_similarity": sim_score}
        )

        _ACTIVE_JOBS[session_id]["completed"].append(expr)
        await _WS_MANAGER.broadcast_session(session_id, {
            "type": "result",
            "expression": expr,
            "image_url": img_url,
            "confidence": sim_score,
            "metrics": {"identity_similarity": sim_score}
        })

    _ACTIVE_JOBS[session_id]["status"] = "complete"
    _ACTIVE_JOBS[session_id]["progress_pct"] = 100.0

    await _WS_MANAGER.broadcast_session(session_id, {
        "type": "progress",
        "status": "complete",
        "progress_pct": 100.0,
        "message": "All 7 expressions successfully generated and validated.",
        "outputs": {
            expr: res["path"] for expr, res in res_data["results"].items()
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
            tb = traceback.format_exc()
            logger.error(f"[QUEUE ERROR] Exception in background worker for session {session_id}:\n{tb}")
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
    payload.expressions = EXPRESSIONS
    return await generate_expressions(payload)

@router.get("/status/{session_id}")
async def get_status(session_id: str):
    job = _ACTIVE_JOBS.get(session_id)
    if not job:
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
    return HistoryService.instance().get_all_sessions()

@router.delete("/history/{session_id}")
async def delete_history_session(session_id: str):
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
    zip_path = Path("d:/synthetic-expr-gen/synthetic-expr-gen/dataset") / f"{session_id}_dataset.zip"
    if zip_path.exists():
        zip_path.unlink()
        removed.append(str(zip_path))
 
    if person_id:
        person_dir = Path("d:/synthetic-expr-gen/synthetic-expr-gen/dataset") / person_id
        if person_dir.exists() and person_dir.is_dir():
            try:
                import shutil
                shutil.rmtree(person_dir)
                removed.append(str(person_dir))
            except Exception as e:
                logger.error(f"Failed to delete subject dataset directory {person_dir}: {e}")

    success = HistoryService.instance().delete_session(session_id)
    if not removed and not success:
        raise HTTPException(status_code=404, detail="Nothing found to delete for this session.")
        
    return {"status": "deleted", "deleted_files_count": len(removed)}

@router.post("/validate")
async def validate_image_gate(payload: GenerateRequest):
    source_path = UPLOAD_DIR / f"{payload.session_id}.png"
    if not source_path.exists():
        raise HTTPException(status_code=404, detail="Session image not found.")
        
    image_bgr = cv2.imread(str(source_path))
    report, _ = validate_image_and_detect_face(image_bgr)
    
    return {
        "passed": report["passed"],
        "reasons": report["reasons"],
        "details": report["metrics"]
    }

# WebSockets Endpoint
@router.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    await _WS_MANAGER.connect(session_id, websocket)
    try:
        job = _ACTIVE_JOBS.get(session_id)
        if job:
            await _WS_MANAGER.send_personal_message({
                "type": "status",
                "job": job
            }, websocket)
            
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error(f"WebSocket error for session {session_id}: {e}")
    finally:
        _WS_MANAGER.disconnect(session_id, websocket)
