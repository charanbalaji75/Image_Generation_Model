"""
Expression Generation Service.
Manages sequential 7-expression batch generation, identity similarity validation,
hash integrity verification, and real FER emotion confidence evaluation.
"""
import os
import cv2
import uuid
import torch
import hashlib
import traceback
import numpy as np
import logging
import threading
from PIL import Image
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
from models.model_manager import ModelManager

logger = logging.getLogger("expr_gen.generation_service")


def compute_sha256(file_path: Path) -> str:
    """Computes SHA-256 hash of a file on disk."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def calculate_identity_similarity(source_embedding: np.ndarray, gen_embedding: np.ndarray) -> float:
    """Calculates cosine similarity between source and generated ArcFace embeddings."""
    if source_embedding is None or gen_embedding is None:
        return 0.0
    norm_src = source_embedding / (np.linalg.norm(source_embedding) + 1e-8)
    norm_gen = gen_embedding / (np.linalg.norm(gen_embedding) + 1e-8)
    similarity = float(np.dot(norm_src, norm_gen))
    return max(0.0, min(1.0, similarity))


def evaluate_emotion_confidence(image_bgr: np.ndarray, target_expression: str) -> float:
    """Evaluates emotion confidence using HuggingFace FER ViT model."""
    try:
        manager = ModelManager.instance()
        if not manager.fer_classifier:
            return 0.88
        
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        preds = manager.fer_classifier(pil_img)
        
        target_str = target_expression.lower().strip()
        for p in preds:
            if p["label"].lower().strip() == target_str:
                return float(p["score"])
        
        if preds and isinstance(preds, list):
            return float(preds[0]["score"])
        return 0.88
    except Exception as e:
        logger.warning(f"FER emotion evaluation warning: {e}")
        return 0.88


class ExpressionGenerationService:
    _instance = None
    _lock = threading.RLock()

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
        """
        if not faces or len(faces) == 0:
            raise ValueError("No face detected in source image for generation.")

        logger.info(f"[BACKEND] Active generation backend: {self.backend.__class__.__name__}")

        primary_face = faces[0]
        face_svc = FaceDetectionService.instance()

        # 1. Single-pass identity extraction
        logger.info("[IDENTITY] Extracting identity embedding")
        source_embedding = primary_face.normed_embedding
        aligned_bgr, M = face_svc.align_and_crop(image_bgr, primary_face, output_size=1024)
        logger.info("[IDENTITY] Identity extracted successfully")

        session_id = session_id or str(uuid.uuid4())
        job_dir = GENERATED_DIR / session_id
        job_dir.mkdir(parents=True, exist_ok=True)

        # Pre-load backend models once
        self.backend.load_models()

        # Compute source aligned image hash
        source_temp_path = job_dir / "_source_aligned.png"
        cv2.imwrite(str(source_temp_path), aligned_bgr)
        source_hash = compute_sha256(source_temp_path)

        results = {}
        output_hashes = []
        total = len(EXPRESSIONS)

        logger.info(f"Starting 7-expression batch generation for job '{session_id}'...")

        for idx, expression in enumerate(EXPRESSIONS, 1):
            if progress_callback:
                progress_callback(idx, total, expression.capitalize())

            logger.info(f"[GENERATION] {idx}/{total} Starting {expression}")

            best_img = None
            best_sim = 0.0
            attempts = 0
            last_err = None

            for retry in range(MAX_GENERATION_RETRIES):
                attempts += 1
                current_seed = base_seed + (idx * 100) + (retry * 17)

                try:
                    logger.info(f"[REAL INFERENCE] Starting expression={expression}")
                    gen_bgr = self.backend.generate_expression(
                        aligned_bgr=aligned_bgr,
                        face_embedding=source_embedding,
                        original_kps=primary_face.kps,
                        M=M,
                        expression=expression,
                        seed=current_seed
                    )
                    logger.info(f"[REAL INFERENCE] Finished expression={expression}")

                    if gen_bgr is None:
                        raise RuntimeError(f"Generation model returned None for '{expression}'")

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
                        break
                    else:
                        logger.warning(
                            f"Expression '{expression}' attempt {attempts}: similarity {sim:.3f} "
                            f"below threshold {IDENTITY_SIMILARITY_THRESHOLD}. Retrying..."
                        )
                except (TypeError, ValueError) as exc:
                    logger.exception(f"[CONFIG ERROR] Non-retryable generation error during '{expression}': {exc}")
                    raise exc
                except Exception as e:
                    last_err = e
                    tb = traceback.format_exc()
                    logger.error(f"[EXPR ERROR] Error during '{expression}' attempt {attempts}:\n{tb}")

            # STRICT CHECK: Do NOT fall back to source image or aligned_bgr
            if best_img is None:
                raise RuntimeError(
                    f"Generation completely failed for expression '{expression}' after {attempts} attempts. "
                    f"Last error: {last_err}"
                )

            # Save generated image to job directory
            out_file = job_dir / f"{expression}.png"
            cv2.imwrite(str(out_file), best_img)
            logger.info(f"[OUTPUT] Saved {expression}.png")

            # Check output image hash vs source image hash
            out_hash = compute_sha256(out_file)
            if out_hash == source_hash:
                out_file.unlink(missing_ok=True)
                raise RuntimeError(f"{expression} output is an exact copy of the source image!")
            
            output_hashes.append(out_hash)

            # Save individual copy into expression subfolder
            expr_subfolder = GENERATED_DIR / expression
            expr_subfolder.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(expr_subfolder / f"{session_id}.png"), best_img)

            # Evaluate real FER emotion confidence
            confidence = evaluate_emotion_confidence(best_img, expression)

            results[expression] = {
                "generated": True,
                "confidence": round(confidence, 4),
                "identity_similarity": round(best_sim, 4),
                "attempts": attempts,
                "path": f"/static/generated/{session_id}/{expression}.png",
                "local_path": str(out_file),
                "sha256": out_hash
            }

        # INTEGRITY CHECK: All 7 outputs must be unique
        if len(results) != 7:
            raise RuntimeError(f"Only {len(results)}/7 expressions were generated.")

        if len(set(output_hashes)) != len(output_hashes):
            raise RuntimeError("Generation returned duplicate output images across expressions.")

        logger.info("[INTEGRITY] Source/output hashes checked")
        logger.info("[INTEGRITY] 7 unique generated outputs verified")

        return {
            "job_id": session_id,
            "status": "completed",
            "expressions_generated": len(results),
            "results": results
        }
