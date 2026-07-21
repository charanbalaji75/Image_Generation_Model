import cv2
import numpy as np
import logging
import torch
from PIL import Image

from config.settings import DEVICE, DTYPE
from config.expressions import PROMPTS
from models.model_manager import ModelManager
from models.InstantID.pipeline_stable_diffusion_xl_instantid import draw_kps

logger = logging.getLogger("expr_gen.expression_generator")

def generate_expression_candidate(
    aligned_bgr: np.ndarray,
    face_embedding: np.ndarray,
    original_kps: np.ndarray,
    M: np.ndarray,
    expression: str,
    seed: int
) -> np.ndarray:
    """
    Generates a single facial expression crop candidate using SDXL + InstantID.
    
    Args:
        aligned_bgr: Aligned 1024x1024 face crop in BGR.
        face_embedding: 512-d ArcFace embedding.
        original_kps: 5 keypoints in original image space.
        M: 2x3 affine matrix used for alignment.
        expression: name of the expression (e.g. "happy").
        seed: random seed for reproducibility.
        
    Returns:
        generated_bgr: 1024x1024 generated BGR face crop.
    """
    expression = expression.lower().strip()
    if expression not in PROMPTS:
        raise ValueError(f"Unknown expression configuration: {expression}")
        
    expr_cfg = PROMPTS[expression]
    
    # 1. Transform keypoints to aligned space
    # face.kps shape is (5, 2). cv2.transform expects (1, N, 2)
    kps_reshaped = np.expand_dims(original_kps, axis=0)
    aligned_kps = cv2.transform(kps_reshaped, M)[0]
    
    # 2. Prepare PIL images
    aligned_rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
    aligned_pil = Image.fromarray(aligned_rgb)
    
    # 3. Draw keypoints conditioning image
    control_image = draw_kps(aligned_pil, aligned_kps)
    
    # 4. Load Models via Manager
    manager = ModelManager.instance()
    manager.load_models()
    
    # 5. Set up generator seed
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    
    # 6. Run pipeline
    logger.info(f"Generating expression '{expression}' using seed {seed}...")
    
    # Temporarily set IP-Adapter scale
    manager.pipe.set_ip_adapter_scale(expr_cfg.identity_weight)
    
    try:
        # InstantID expects embedding as a tensor of shape [1, 512] or [1, 1, 512]
        # and pipeline expects image_embeds
        emb_tensor = torch.from_numpy(face_embedding).unsqueeze(0).to(DEVICE, dtype=DTYPE)
        
        output = manager.pipe(
            prompt=expr_cfg.positive_prompt,
            negative_prompt=expr_cfg.negative_prompt,
            image=control_image,
            image_embeds=emb_tensor,
            num_inference_steps=int(expr_cfg.steps),
            guidance_scale=float(expr_cfg.cfg_scale),
            controlnet_conditioning_scale=float(expr_cfg.controlnet_weight),
            generator=generator,
            height=1024,
            width=1024
        )
        
        gen_pil = output.images[0]
        gen_bgr = cv2.cvtColor(np.array(gen_pil), cv2.COLOR_RGB2BGR)
        return gen_bgr
        
    except Exception as e:
        logger.error(f"Error during generative model inference for '{expression}': {e}")
        raise e
