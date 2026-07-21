import logging
import numpy as np

from config.settings import (
    MAX_GENERATION_RETRIES,
    IDENTITY_WEIGHT,
    EXPRESSION_WEIGHT,
    QUALITY_WEIGHT
)
from pipeline.expression_generator import generate_expression_candidate
from pipeline.validation import validate_candidate

logger = logging.getLogger("expr_gen.retry_manager")

def calculate_quality_score(blur_score: float) -> float:
    """Helper to convert laplacian blur variance to [0, 1] range score."""
    # Variance of 200+ is very sharp, so we normalize by 200 and clamp to 1.0
    return min(blur_score / 200.0, 1.0)

def generate_with_retry(
    aligned_source_bgr: np.ndarray,
    face_embedding: np.ndarray,
    original_kps: np.ndarray,
    M: np.ndarray,
    expression: str,
    base_seed: int
) -> tuple[np.ndarray, dict, dict]:
    """
    Generates and validates candidates in a loop up to MAX_GENERATION_RETRIES.
    Selects the candidate with the highest composite score if none passes all checks.
    
    Returns:
        (best_gen_bgr, best_metrics, validation_results)
    """
    candidates = []
    
    seed = base_seed
    retry_count = 0
    
    while retry_count < MAX_GENERATION_RETRIES:
        logger.info(f"Generating candidate for '{expression}' (Attempt {retry_count + 1}/{MAX_GENERATION_RETRIES})...")
        
        # 1. Generate the face crop
        try:
            candidate_bgr = generate_expression_candidate(
                aligned_bgr=aligned_source_bgr,
                face_embedding=face_embedding,
                original_kps=original_kps,
                M=M,
                expression=expression,
                seed=seed
            )
        except Exception as e:
            logger.error(f"Failed to generate candidate on attempt {retry_count + 1}: {e}")
            seed += 100
            retry_count += 1
            continue
            
        # 2. Run validations
        passed, val_results = validate_candidate(
            gen_bgr=candidate_bgr,
            original_emb=face_embedding,
            target_expression=expression,
            aligned_source_bgr=aligned_source_bgr
        )
        
        # 3. Calculate composite score
        id_score = val_results["identity_similarity"]
        exp_score = val_results["expression_score"]
        qual_score = calculate_quality_score(val_results["blur_score"])
        
        composite_score = (
            IDENTITY_WEIGHT * id_score +
            EXPRESSION_WEIGHT * exp_score +
            QUALITY_WEIGHT * qual_score
        )
        
        val_results["composite_score"] = composite_score
        
        logger.info(
            f"Candidate for '{expression}' evaluation: id_similarity={id_score:.3f}, "
            f"expression_score={exp_score:.3f}, blur_score={val_results['blur_score']:.1f}, "
            f"composite_score={composite_score:.3f}, passed_all_gates={passed}"
        )
        
        candidate_item = {
            "image_bgr": candidate_bgr,
            "metrics": val_results["metrics"],
            "val_results": val_results,
            "score": composite_score,
            "passed": passed
        }
        
        candidates.append(candidate_item)
        
        if passed:
            logger.info(f"Candidate passed all gates for '{expression}' on attempt {retry_count + 1}!")
            return candidate_bgr, val_results["metrics"], val_results
            
        # Modify parameters for the next attempt: increment seed and log warning
        logger.warning(f"Candidate failed gates: {val_results['reasons']}. Adjusting seed and retrying...")
        seed += 100
        retry_count += 1

    # If no candidate passed all gates, pick the highest-scoring candidate
    if not candidates:
        raise RuntimeError(f"Failed to generate any valid candidate for '{expression}' across all retries.")
        
    best_candidate = max(candidates, key=lambda c: c["score"])
    logger.warning(
        f"No candidate passed all gates for '{expression}'. "
        f"Returning best candidate (score: {best_candidate['score']:.3f}) with warnings."
    )
    
    return best_candidate["image_bgr"], best_candidate["metrics"], best_candidate["val_results"]
