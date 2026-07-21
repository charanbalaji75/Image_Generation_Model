"""
Core generative pipeline: Stable Diffusion XL + ControlNet (face landmarks)
+ InstantID / IP-Adapter FaceID for identity preservation.

This wraps the HF `diffusers` StableDiffusionXLControlNetPipeline and attaches
IP-Adapter weights for identity conditioning.
"""
import logging
import numpy as np
import torch
from PIL import Image

# Monkey-patch transformers.utils to resolve FLAX_WEIGHTS_NAME missing in transformers v5
import transformers.utils
if not hasattr(transformers.utils, "FLAX_WEIGHTS_NAME"):
    transformers.utils.FLAX_WEIGHTS_NAME = "flax_model.msgpack"

from diffusers import (
    StableDiffusionXLControlNetPipeline,
    ControlNetModel,
    EulerAncestralDiscreteScheduler,
)

from utils.config import (
    SDXL_MODEL_ID,
    CONTROLNET_MODEL_ID,
    IP_ADAPTER_REPO,
    IP_ADAPTER_WEIGHTS,
    DEVICE,
    DTYPE,
    IMAGE_SIZE,
    IDENTITY_STRENGTH,
    COMPILE_UNET,
)

logger = logging.getLogger("expr_gen.stable_diffusion")


class ExpressionGenerator:
    """Lazily-loaded singleton wrapper around the SDXL + ControlNet + IP-Adapter pipeline."""

    _instance = None

    def __init__(self):
        self.pipe = None
        self._loaded = False

    @classmethod
    def instance(cls) -> "ExpressionGenerator":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def load(self):
        """Loads model weights. Call once at startup (or lazily on first request)."""
        if self._loaded:
            return

        # Auto-detect CUDA, ROCm, CPU
        is_rocm = hasattr(torch.version, "hip") and torch.version.hip is not None
        device_name = "CPU"
        if torch.cuda.is_available():
            device_name = "ROCm" if is_rocm else "CUDA"
            
        logger.info(f"ExpressionGenerator: detected inference device: {device_name} (precision: {DTYPE})")

        # 1. Load ControlNet Model
        controlnet = None
        try:
            logger.info(f"Loading ControlNet Model '{CONTROLNET_MODEL_ID}' (local-only check)...")
            controlnet = ControlNetModel.from_pretrained(
                CONTROLNET_MODEL_ID,
                subfolder="ControlNetModel",
                torch_dtype=DTYPE,
                local_files_only=True
            )
            logger.info("ControlNet Model loaded successfully from local cache.")
        except Exception as e:
            logger.warning(f"ControlNet local load bypassed or failed: {e}. Fetching/downloading online...")
            try:
                controlnet = ControlNetModel.from_pretrained(
                    CONTROLNET_MODEL_ID,
                    subfolder="ControlNetModel",
                    torch_dtype=DTYPE,
                    local_files_only=False
                )
                logger.info("ControlNet Model loaded successfully from Hugging Face Hub.")
            except Exception as ex:
                logger.error(f"Fatal: Failed to load ControlNet model: {ex}")
                raise ex

        # 2. Load SDXL ControlNet Pipeline
        self.pipe = None
        # Try loading with fp16 variant locally first (since download_models.py caches variant="fp16")
        try:
            logger.info(f"Loading SDXL Pipeline '{SDXL_MODEL_ID}' (local-only, variant='fp16')...")
            self.pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
                SDXL_MODEL_ID,
                controlnet=controlnet,
                torch_dtype=DTYPE,
                variant="fp16",
                local_files_only=True
            )
            logger.info("SDXL Pipeline loaded successfully from local cache (fp16 variant).")
        except Exception as e:
            logger.warning(f"SDXL local load with fp16 failed: {e}. Trying online or other variants...")
            # Try online load with fp16 variant
            try:
                logger.info(f"Loading SDXL Pipeline '{SDXL_MODEL_ID}' online (variant='fp16')...")
                self.pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
                    SDXL_MODEL_ID,
                    controlnet=controlnet,
                    torch_dtype=DTYPE,
                    variant="fp16",
                    local_files_only=False
                )
                logger.info("SDXL Pipeline loaded successfully from Hub (fp16 variant).")
            except Exception as ex:
                logger.warning(f"SDXL load with fp16 variant failed: {ex}. Trying variant=None...")
                # Try loading without variant
                try:
                    self.pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
                        SDXL_MODEL_ID,
                        controlnet=controlnet,
                        torch_dtype=DTYPE,
                        local_files_only=False
                    )
                    logger.info("SDXL Pipeline loaded successfully from Hub with default variant.")
                except Exception as ex_none:
                    logger.error(f"Fatal: Failed to load SDXL Pipeline: {ex_none}")
                    raise ex_none

        # 3. Configure Scheduler
        self.pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(
            self.pipe.scheduler.config
        )

        # 4. Load IP-Adapter weights (ip-adapter-faceid_sdxl.bin)
        try:
            logger.info(f"Loading IP-Adapter from '{IP_ADAPTER_REPO}' with weight_name='{IP_ADAPTER_WEIGHTS}' (local-only)...")
            self.pipe.load_ip_adapter(
                IP_ADAPTER_REPO,
                subfolder="",
                weight_name=IP_ADAPTER_WEIGHTS,
                image_encoder_folder=None,
                local_files_only=True
            )
            logger.info("IP-Adapter loaded successfully from local cache.")
        except Exception as e:
            logger.warning(f"IP-Adapter local load failed: {e}. Loading online...")
            try:
                self.pipe.load_ip_adapter(
                    IP_ADAPTER_REPO,
                    subfolder="",
                    weight_name=IP_ADAPTER_WEIGHTS,
                    image_encoder_folder=None,
                    local_files_only=False
                )
                logger.info("IP-Adapter loaded successfully from Hub.")
            except Exception as ex:
                logger.error(f"Fatal: Failed to load IP-Adapter: {ex}")
                raise ex

        self.pipe.set_ip_adapter_scale(IDENTITY_STRENGTH)

        # Offload logic / hardware setup
        if DEVICE == "cuda":
            logger.info("Configuring pipeline for CUDA execution...")
            self.pipe.to("cuda")
            self.pipe.enable_model_cpu_offload()
            self.pipe.enable_vae_slicing()
            try:
                self.pipe.enable_xformers_memory_efficient_attention()
                logger.info("Xformers attention optimization enabled.")
            except Exception as e:
                logger.info(f"Xformers attention optimization skipped: {e}")
        else:
            logger.info("Configuring pipeline for CPU execution...")
            self.pipe.to("cpu")
            self.pipe.enable_attention_slicing()

        # Optional PyTorch UNet compilation (performance compile)
        if COMPILE_UNET:
            try:
                logger.info("Compiling UNet model graph using torch.compile()...")
                self.pipe.unet = torch.compile(self.pipe.unet, mode="reduce-overhead")
                logger.info("UNet compilation completed successfully.")
            except Exception as e:
                logger.info(f"torch.compile() bypassed or failed on this platform: {e}")

        self._loaded = True
        logger.info("All model components successfully initialized and loaded into expression generation pipeline.")

    def generate(
        self,
        face_embedding: np.ndarray,
        control_image: Image.Image,
        expression: str,
        seed: int | None = None,
    ) -> Image.Image:
        """
        face_embedding: identity embedding from InsightFace
        control_image: face-landmark conditioning image for ControlNet
        expression: name of the expression (e.g. happy, sad)
        """
        self.load()

        from utils.prompts import PROMPTS
        if expression not in PROMPTS:
            raise ValueError(f"Unknown expression configuration: {expression}")
            
        expr_cfg = PROMPTS[expression]

        # Dynamically scale the identity influence of IP-Adapter based on expression configuration
        self.pipe.set_ip_adapter_scale(expr_cfg.identity_weight)

        generator = None
        if seed is not None:
            generator = torch.Generator(device=DEVICE).manual_seed(seed)

        embeds = torch.from_numpy(face_embedding).unsqueeze(0).to(DEVICE, dtype=DTYPE)

        logger.info(f"Generating expression '{expression}' using seed {seed} (identity scale: {expr_cfg.identity_weight})...")
        result = self.pipe(
            prompt=expr_cfg.positive_prompt,
            negative_prompt=expr_cfg.negative_prompt,
            image=control_image,
            ip_adapter_image_embeds=[embeds],
            num_inference_steps=int(expr_cfg.steps),
            guidance_scale=float(expr_cfg.cfg_scale),
            controlnet_conditioning_scale=float(expr_cfg.controlnet_weight),
            height=IMAGE_SIZE,
            width=IMAGE_SIZE,
            generator=generator,
        )
        logger.info(f"Successfully generated expression '{expression}' image.")
        return result.images[0]

    def generate_all_expressions(
        self,
        face_embedding: np.ndarray,
        control_image: Image.Image,
        seed: int | None = None,
    ) -> dict[str, Image.Image]:
        from utils.prompts import PROMPTS
        outputs = {}
        for expression in PROMPTS.keys():
            outputs[expression] = self.generate(
                face_embedding=face_embedding,
                control_image=control_image,
                expression=expression,
                seed=seed,
            )
        return outputs
