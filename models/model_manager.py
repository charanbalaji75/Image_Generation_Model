import logging
import os

# Monkey-patch transformers.utils to resolve FLAX_WEIGHTS_NAME missing in transformers v5
import transformers.utils
if not hasattr(transformers.utils, "FLAX_WEIGHTS_NAME"):
    transformers.utils.FLAX_WEIGHTS_NAME = "flax_model.msgpack"

import torch
from pathlib import Path
from diffusers.models import ControlNetModel
from transformers import pipeline
from insightface.app import FaceAnalysis

from config.settings import (
    DEVICE,
    DTYPE,
    SDXL_MODEL_ID,
    CONTROLNET_MODEL_ID,
    IP_ADAPTER_WEIGHTS,
    FER_MODEL_ID
)

logger = logging.getLogger("expr_gen.model_manager")

import threading
class ModelManager:
    _instance = None
    _lock = threading.RLock()  # RLock so load_models() can call load_face_analysis() without deadlock

    def __init__(self):
        self.pipe = None
        self.face_analysis = None
        self.fer_classifier = None
        self._loaded = False

    @classmethod
    def instance(cls) -> "ModelManager":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def load_face_analysis(self):
        """Loads only InsightFace face analysis (fast, lightweight) for face validation/detection."""
        if self.face_analysis is not None:
            return self.face_analysis

        with self._lock:
            if self.face_analysis is not None:
                return self.face_analysis

            os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
            try:
                logger.info("Initializing InsightFace FaceAnalysis (antelopev2)...")
                import onnxruntime
                avail_providers = onnxruntime.get_available_providers()
                has_cuda_onnx = "CUDAExecutionProvider" in avail_providers
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if has_cuda_onnx else ["CPUExecutionProvider"]
                ctx_id = 0 if has_cuda_onnx else -1

                self.face_analysis = FaceAnalysis(name="antelopev2", providers=providers)
                self.face_analysis.prepare(ctx_id=ctx_id, det_size=(640, 640))
                logger.info("InsightFace successfully initialized for face detection.")
                return self.face_analysis
            except Exception as e:
                logger.error(f"Error loading InsightFace: {e}")
                raise e

    def load_models(self):
        """Loads all pretrained models once and stores them in memory."""
        if self._loaded:
            return

        with self._lock:
            if self._loaded:
                return

            os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
            logger.info(f"ModelManager: Initializing models on device: {DEVICE} (precision: {DTYPE})")

            # 1. Load InsightFace App
            self.load_face_analysis()

            # 2. Load ControlNet Model
            try:
                logger.info(f"Loading InstantID ControlNet Model from local path '{CONTROLNET_MODEL_ID}'...")
                controlnet = ControlNetModel.from_pretrained(
                    CONTROLNET_MODEL_ID,
                    subfolder="ControlNetModel",
                    torch_dtype=DTYPE,
                    local_files_only=True
                )
                logger.info("ControlNet Model loaded successfully.")
            except Exception as e:
                logger.error(f"Failed to load ControlNet Model: {e}")
                raise e

            # 3. Load SDXL InstantID Pipeline
            try:
                from models.InstantID.pipeline_stable_diffusion_xl_instantid import StableDiffusionXLInstantIDPipeline
                
                logger.info(f"Loading SDXL base pipeline '{SDXL_MODEL_ID}' (local-only, variant='fp16')...")
                try:
                    self.pipe = StableDiffusionXLInstantIDPipeline.from_pretrained(
                        SDXL_MODEL_ID,
                        controlnet=controlnet,
                        torch_dtype=DTYPE,
                        variant="fp16",
                        local_files_only=True
                    )
                    logger.info("SDXL InstantID Pipeline loaded successfully from local cache (fp16 variant).")
                except Exception as e_local:
                    logger.warning(f"SDXL local load with fp16 variant failed: {e_local}. Trying online/default fallback...")
                    try:
                        self.pipe = StableDiffusionXLInstantIDPipeline.from_pretrained(
                            SDXL_MODEL_ID,
                            controlnet=controlnet,
                            torch_dtype=DTYPE,
                            local_files_only=False
                        )
                        logger.info("SDXL InstantID Pipeline loaded successfully (online fallback/default variant).")
                    except Exception as e_fatal:
                        logger.error(f"Fatal: Failed to load SDXL InstantID Pipeline: {e_fatal}")
                        raise e_fatal
            except Exception as e:
                logger.error(f"Failed to load SDXL base pipeline: {e}")
                raise e

            # 4. Load IP-Adapter weights
            try:
                logger.info(f"Loading IP-Adapter weights from '{IP_ADAPTER_WEIGHTS}'...")
                if not os.path.exists(IP_ADAPTER_WEIGHTS):
                    raise FileNotFoundError(f"Missing required model weights at '{IP_ADAPTER_WEIGHTS}'")
                self.pipe.load_ip_adapter_instantid(IP_ADAPTER_WEIGHTS)
                logger.info("IP-Adapter weights loaded successfully.")
            except Exception as e:
                logger.error(f"Failed to load IP-Adapter weights: {e}")
                raise e

            # 5. Load FER Emotion Classifier
            try:
                logger.info(f"Loading FER validation classifier '{FER_MODEL_ID}' locally first...")
                from transformers import AutoImageProcessor, AutoModelForImageClassification
                device_idx = 0 if DEVICE == "cuda" else -1
                try:
                    processor = AutoImageProcessor.from_pretrained(FER_MODEL_ID, local_files_only=True)
                    model = AutoModelForImageClassification.from_pretrained(FER_MODEL_ID, local_files_only=True)
                    self.fer_classifier = pipeline(
                        "image-classification",
                        model=model,
                        image_processor=processor,
                        device=device_idx
                    )
                    logger.info("FER Classifier loaded successfully from local cache.")
                except Exception as e_local:
                    logger.warning(f"Failed to load FER model locally: {e_local}. Trying online fallback...")
                    token = os.environ.get("HF_TOKEN", False)
                    try:
                        self.fer_classifier = pipeline(
                            "image-classification",
                            model=FER_MODEL_ID,
                            device=device_idx,
                            token=token
                        )
                    except Exception as e_token:
                        logger.warning(f"Online load with default token failed ({e_token}). Retrying unauthenticated (token=False)...")
                        self.fer_classifier = pipeline(
                            "image-classification",
                            model=FER_MODEL_ID,
                            device=device_idx,
                            token=False
                        )
                    logger.info("FER Classifier loaded successfully online.")
            except Exception as e:
                logger.error(f"Failed to load FER model: {e}")
                raise e

            # 6. Apply VRAM optimizations if on CUDA
            if DEVICE == "cuda":
                logger.info("Applying VRAM optimizations for 6GB GPU (enable_model_cpu_offload + VAE slicing & tiling)...")
                try:
                    self.pipe.enable_model_cpu_offload()
                    logger.info("Model CPU offloading enabled successfully.")
                except Exception as e_offload:
                    logger.warning(f"Model CPU offload setup note: {e_offload}. Falling back to pipe.to('cuda')...")
                    self.pipe.to("cuda", dtype=DTYPE)

                if hasattr(self.pipe, "image_proj_model") and self.pipe.image_proj_model is not None:
                    self.pipe.image_proj_model.to(DTYPE)

                self.pipe.enable_vae_slicing()
                self.pipe.enable_vae_tiling()
                try:
                    self.pipe.enable_xformers_memory_efficient_attention()
                    logger.info("Xformers memory efficient attention enabled.")
                except Exception:
                    pass
            else:
                self.pipe.to("cpu")
                self.pipe.enable_attention_slicing()

            self._loaded = True
            logger.info("All models loaded successfully.")
