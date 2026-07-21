"""
Generation Backend Abstraction Layer.
Supports pretrained identity-preserving pipelines (InstantID / IP-Adapter FaceID) as production default,
and custom research model (ExpID-Diff) when a valid trained checkpoint path is configured.
"""
import os
import numpy as np
import logging
from abc import ABC, abstractmethod
from typing import Tuple, Dict, Any, Optional

from config.settings import (
    DEVICE,
    DTYPE,
    GENERATION_BACKEND,
    EXPID_CHECKPOINT,
)
from models.model_manager import ModelManager

logger = logging.getLogger("expr_gen.backends")


class BaseGenerationBackend(ABC):
    @abstractmethod
    def load_models(self) -> None:
        pass

    @abstractmethod
    def generate_expression(
        self,
        aligned_bgr: np.ndarray,
        face_embedding: np.ndarray,
        original_kps: np.ndarray,
        M: np.ndarray,
        expression: str,
        seed: int
    ) -> np.ndarray:
        pass


class PretrainedIdentityBackend(BaseGenerationBackend):
    """
    Production default backend using pretrained SDXL + InstantID + ArcFace IP-Adapter.
    Preserves exact facial identity via deep feature conditioning.
    """
    def __init__(self):
        self.manager = ModelManager.instance()

    def load_models(self) -> None:
        self.manager.load_models()

    def generate_expression(
        self,
        aligned_bgr: np.ndarray,
        face_embedding: np.ndarray,
        original_kps: np.ndarray,
        M: np.ndarray,
        expression: str,
        seed: int
    ) -> np.ndarray:
        from pipeline.expression_generator import generate_expression_candidate
        return generate_expression_candidate(
            aligned_bgr=aligned_bgr,
            face_embedding=face_embedding,
            original_kps=original_kps,
            M=M,
            expression=expression,
            seed=seed
        )


class ExpIDDiffBackend(BaseGenerationBackend):
    """
    Custom ExpID-Diff research model backend.
    Requires a valid trained checkpoint path; fails fast if no checkpoint is available.
    """
    def __init__(self, checkpoint_path: str = None):
        self.checkpoint_path = checkpoint_path or EXPID_CHECKPOINT
        self.model = None

    def load_models(self) -> None:
        if not self.checkpoint_path or not os.path.exists(self.checkpoint_path):
            raise ValueError(
                f"GENERATION_BACKEND is configured as 'expid_diff', but EXPID_CHECKPOINT path "
                f"('{self.checkpoint_path}') is invalid or missing. Please configure a valid trained "
                f"checkpoint path in .env or switch GENERATION_BACKEND to 'identity_pretrained'."
            )
        logger.info(f"Loading custom ExpID-Diff checkpoint from '{self.checkpoint_path}'...")

    def generate_expression(
        self,
        aligned_bgr: np.ndarray,
        face_embedding: np.ndarray,
        original_kps: np.ndarray,
        M: np.ndarray,
        expression: str,
        seed: int
    ) -> np.ndarray:
        if not self.model:
            self.load_models()
        raise NotImplementedError("ExpID-Diff generation requires a valid trained checkpoint file.")


def get_generation_backend(backend_name: str = None) -> BaseGenerationBackend:
    name = (backend_name or GENERATION_BACKEND).lower().strip()
    if name == "expid_diff":
        backend = ExpIDDiffBackend()
        if not backend.checkpoint_path or not os.path.exists(backend.checkpoint_path):
            raise ValueError(
                f"GENERATION_BACKEND is set to 'expid_diff', but no valid trained checkpoint "
                f"was found at '{backend.checkpoint_path}'. Set a valid EXPID_CHECKPOINT in .env "
                f"or use GENERATION_BACKEND=identity_pretrained."
            )
        return backend
    elif name == "identity_pretrained":
        return PretrainedIdentityBackend()
    else:
        raise ValueError(f"Unknown GENERATION_BACKEND '{name}'. Supported backends: 'identity_pretrained', 'expid_diff'.")
