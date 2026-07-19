import cv2
import numpy as np
from typing import Dict, List

from utils.config import EXPRESSIONS
from inference.generate import generate_expression_crop


def generate_all_expressions(
    source_bgr: np.ndarray,
    face_embedding: np.ndarray,
    expressions: List[str] = None,
    seed: int = 42,
    num_steps: int = 50,
    batch_mode: str = "sequential",
    micro_batch_size: int = 2
) -> Dict[str, np.ndarray]:
    """
    Generates target expression crops for all specified expressions sequentially.
    Uses TPS-bypass mode (see generate_expression_crop for rationale).

    Args:
        source_bgr: Source face image in BGR format (e.g. aligned crop).
        face_embedding: ArcFace embedding of the source face [512].
        expressions: List of expressions to generate (default: all 7 config expressions).
        seed: Kept for API compatibility (not used in TPS mode).
        num_steps: Kept for API compatibility (not used in TPS mode).
        batch_mode: Kept for API compatibility.
        micro_batch_size: Kept for API compatibility.

    Returns:
        results: Dictionary mapping expression name to generated 1024x1024 BGR crop.
    """
    if expressions is None:
        expressions = EXPRESSIONS

    expressions = [e.lower().strip() for e in expressions]

    results = {}
    for expr in expressions:
        results[expr] = generate_expression_crop(
            source_bgr=source_bgr,
            face_embedding=face_embedding,
            expression=expr,
            seed=seed,
            num_steps=num_steps
        )

    return results
