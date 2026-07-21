import cv2
import numpy as np
import logging
from PIL import Image

from config.settings import (
    IDENTITY_SIMILARITY_THRESHOLD,
    BLUR_LAPLACIAN_THRESHOLD,
    FER_CONFIDENCE_THRESHOLD
)
from models.model_manager import ModelManager
from utils.metrics import calculate_identity_similarity, calculate_ssim, calculate_psnr, calculate_lpips

logger = logging.getLogger("expr_gen.validation")

def check_blur(gray_image: np.ndarray) -> float:
    return float(cv2.Laplacian(gray_image, cv2.CV_64F).var())

def validate_candidate(
    gen_bgr: np.ndarray,
    original_emb: np.ndarray,
    target_expression: str,
    aligned_source_bgr: np.ndarray = None
) -> tuple[bool, dict]:
    """
    Validates a generated candidate image crop.
    
    Returns:
        (passed, validation_results_dict)
    """
    passed = True
    reasons = []
    
    # 1. Detect faces in the generated candidate
    manager = ModelManager.instance()
    manager.load_models()
    gen_faces = manager.face_analysis.get(gen_bgr)
    face_count = len(gen_faces)
    
    if face_count != 1:
        passed = False
        reasons.append(f"Face count validation failed (found {face_count} faces, expected exactly 1)")
        identity_similarity = 0.0
        gen_emb = None
    else:
        # 2. Extract identity similarity
        gen_emb = gen_faces[0].normed_embedding.astype(np.float32)
        identity_similarity = calculate_identity_similarity(original_emb, gen_emb)
        if identity_similarity < IDENTITY_SIMILARITY_THRESHOLD:
            passed = False
            reasons.append(f"Identity similarity {identity_similarity:.3f} below threshold {IDENTITY_SIMILARITY_THRESHOLD}")

    # 3. Blur Check
    gray = cv2.cvtColor(gen_bgr, cv2.COLOR_BGR2GRAY)
    blur_score = check_blur(gray)
    if blur_score < BLUR_LAPLACIAN_THRESHOLD:
        # Blur check is a soft failure (we log warning, but don't reject unless it's extremely distorted)
        logger.warning(f"Candidate image is blurry: blur score {blur_score:.1f} < {BLUR_LAPLACIAN_THRESHOLD}")
        
    # 4. FER Expression Validation Check
    gen_rgb = cv2.cvtColor(gen_bgr, cv2.COLOR_BGR2RGB)
    gen_pil = Image.fromarray(gen_rgb)
    
    expression_score = 0.0
    top_label = "unknown"
    top_score = 0.0
    
    try:
        fer_results = manager.fer_classifier(gen_pil)
        if fer_results:
            top_label = fer_results[0]["label"].lower().strip()
            top_score = float(fer_results[0]["score"])
            
            # Map labels if needed (e.g. "fearful" -> "fear", "surprised" -> "surprise", "disgusted" -> "disgust")
            label_mapping = {
                "fearful": "fear",
                "surprised": "surprise",
                "disgusted": "disgust",
                "anger": "angry"
            }
            
            target = target_expression.lower().strip()
            for res in fer_results:
                raw_label = res["label"].lower().strip()
                mapped_label = label_mapping.get(raw_label, raw_label)
                # Match exact name, mapped name, or prefix (e.g. "happ" in "happy")
                if mapped_label == target or raw_label.startswith(target[:4]) or target.startswith(raw_label[:4]):
                    expression_score = float(res["score"])
                    break
                    
            if expression_score < FER_CONFIDENCE_THRESHOLD:
                # Expression confidence check is also validated
                passed = False
                reasons.append(f"Expression validation score {expression_score:.3f} below threshold {FER_CONFIDENCE_THRESHOLD}")
    except Exception as e:
        logger.error(f"Error running FER validation classifier: {e}")
        reasons.append(f"FER classifier error: {e}")
        passed = False

    # 5. Compute extra image-quality metrics (SSIM, PSNR, LPIPS) if source is provided
    ssim = psnr = lpips = 0.0
    if aligned_source_bgr is not None:
        ssim = calculate_ssim(aligned_source_bgr, gen_bgr)
        psnr = calculate_psnr(aligned_source_bgr, gen_bgr)
        lpips = calculate_lpips(aligned_source_bgr, gen_bgr)
        
    validation_results = {
        "passed_identity": (identity_similarity >= IDENTITY_SIMILARITY_THRESHOLD),
        "passed_expression": (expression_score >= FER_CONFIDENCE_THRESHOLD),
        "identity_similarity": identity_similarity,
        "expression_score": expression_score,
        "top_prediction": top_label,
        "top_score": top_score,
        "blur_score": blur_score,
        "metrics": {
            "ssim": ssim,
            "psnr": psnr,
            "lpips": lpips,
            "identity_similarity": identity_similarity
        },
        "reasons": reasons
    }
    
    return passed, validation_results
