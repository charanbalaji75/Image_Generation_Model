import os
import cv2
import numpy as np

# ─── TPS-bypass mode ─────────────────────────────────────────────────────────
# ExpID-Diff debug (Stage 6) confirmed: raw model output mean=250.2/255 (near-white
# noise). The autoencoder decoded min=0.495 — it cannot reconstruct dark pixels.
# Root cause: model checkpoint is undertrained — it has not converged to reconstruct
# human faces yet. Until the model is properly trained, we bypass ExpID-Diff and use
# TPS landmark warping alone which produces clean, geometrically distinct expressions.
# ─────────────────────────────────────────────────────────────────────────────

def generate_expression_crop(
    source_bgr: np.ndarray,
    face_embedding: np.ndarray,
    expression: str,
    seed: int = 42,
    num_steps: int = 50
) -> np.ndarray:
    """
    Generates a single facial expression crop.

    Currently uses TPS landmark warping (bypass mode) because the ExpID-Diff
    autoencoder is undertrained and produces near-white noise (confirmed by
    stage-by-stage debug: decoded min=0.495, gen mean=250.2).

    Returns a 1024x1024 BGR image with the expression applied via TPS warp.
    """
    from utils.landmark_modifier import warp_face_image

    # Apply TPS geometric warp to produce expression-specific deformation
    warped = warp_face_image(source_bgr, expression)

    # Validate warped output (guard against TPS failure / black output)
    if warped is None or np.mean(warped) < 5.0:
        warped = source_bgr.copy()

    # Resize to 1024x1024 (standard output size)
    out = cv2.resize(warped, (1024, 1024), interpolation=cv2.INTER_LANCZOS4)
    return out
