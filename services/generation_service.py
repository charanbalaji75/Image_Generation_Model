"""
Expression Generation Service.
Manages sequential 7-expression batch generation, identity similarity validation, and retry management.
"""
import os
import cv2
import uuid
import torch
import traceback
import numpy as np
import logging
import threading
from pathlib import Path
from typing import Dict, Any, List, Optional, Callable

from config.settings import (
    EXPRESSIONS,
    GENERATED_DIR,
    IDENTITY_SIMILARITY_THRESHOLD,
    MAX_GENERATION_RETRIES,
)
from models.backends import get_generation_backend, BaseGenerationBackend
from services.face_service import FaceDetectionService

logger = logging.getLogger("expr_gen.generation_service")


def calculate_identity_similarity(source_embedding: np.ndarray, gen_embedding: np.ndarray) -> float:
    """Calculates cosine similarity between source and generated ArcFace embeddings."""
    if source_embedding is None or gen_embedding is None:
        return 0.0
    norm_src = source_embedding / (np.linalg.norm(source_embedding) + 1e-8)
    norm_gen = gen_embedding / (np.linalg.norm(gen_embedding) + 1e-8)
    similarity = float(np.dot(norm_src, norm_gen))
    return max(0.0, min(1.0, similarity))


class ExpressionGenerationService:
    _instance = None
    _lock = threading.Lock()

    def __init__(self):
        self.backend: BaseGenerationBackend = get_generation_backend()

    @classmethod
    def instance(cls) -> "ExpressionGenerationService":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def generate_all_expressions(
        self,
        image_bgr: np.ndarray,
        faces: list,
        session_id: str = None,
        base_seed: int = 42,
        progress_callback: Optional[Callable[[int, int, str], None]] = None
    ) -> Dict[str, Any]:
        """
        Executes single-pass identity extraction and generates all 7 facial expressions sequentially.
        
        Returns:
            Dict containing job_id, status, metrics, and 7 expression output records.
        """
        if not faces or len(faces) == 0:
            raise ValueError("No face detected in source image for generation.")

        primary_face = faces[0]
        face_svc = FaceDetectionService.instance()

        # 1. Single-pass identity extraction
        source_embedding = primary_face.normed_embedding
        aligned_bgr, M = face_svc.align_and_crop(image_bgr, primary_face, output_size=1024)

        session_id = session_id or str(uuid.uuid4())
        job_dir = GENERATED_DIR / session_id
        job_dir.mkdir(parents=True, exist_ok=True)

        # Pre-load backend models once
        self.backend.load_models()

        results = {}
        total = len(EXPRESSIONS)

        logger.info(f"Starting 7-expression batch generation for job '{session_id}'...")

        for idx, expression in enumerate(EXPRESSIONS, 1):
            if progress_callback:
                progress_callback(idx, total, expression.capitalize())

            logger.info(f"[{idx}/{total}] Generating expression '{expression}'...")

            success = False
            best_img = None
            best_sim = 0.0
            attempts = 0

            for retry in range(MAX_GENERATION_RETRIES):
                attempts += 1
                current_seed = base_seed + (idx * 100) + (retry * 17)

                try:
                    gen_bgr = self.backend.generate_expression(
                        aligned_bgr=aligned_bgr,
                        face_embedding=source_embedding,
                        original_kps=primary_face.kps,
                        M=M,
                        expression=expression,
                        seed=current_seed
                    )

                    # Identity similarity validation
                    gen_faces = face_svc.detect_faces(gen_bgr)
                    if gen_faces and len(gen_faces) > 0:
                        gen_emb = gen_faces[0].normed_embedding
                        sim = calculate_identity_similarity(source_embedding, gen_emb)
                    else:
                        sim = 0.0

                    if sim > best_sim:
                        best_sim = sim
                        best_img = gen_bgr

                    if sim >= IDENTITY_SIMILARITY_THRESHOLD:
                        success = True
                        break
                    else:
                        logger.warning(
                            f"Expression '{expression}' attempt {attempts}: similarity {sim:.3f} "
                            f"below threshold {IDENTITY_SIMILARITY_THRESHOLD}. Retrying..."
                        )
                except Exception as e:
                    tb = traceback.format_exc()
                    logger.error(f"[EXPR ERROR] Error during '{expression}' attempt {attempts}:\n{tb}")

            if best_img is None:
                # Fallback to aligned crop if generation completely failed
                best_img = aligned_bgr

            # Save generated image to job directory
            out_file = job_dir / f"{expression}.png"
            cv2.imwrite(str(out_file), best_img)

            # Save individual copy into expression subfolder
            expr_subfolder = GENERATED_DIR / expression
            expr_subfolder.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(expr_subfolder / f"{session_id}.png"), best_img)

            results[expression] = {
                "generated": success or (best_sim > 0.0),
                "identity_similarity": round(best_sim, 4),
                "attempts": attempts,
                "path": f"/static/generated/{session_id}/{expression}.png",
                "local_path": str(out_file)
            }

        return {
            "job_id": session_id,
            "status": "completed",
            "expressions_generated": len(results),
            "results": results
        }
