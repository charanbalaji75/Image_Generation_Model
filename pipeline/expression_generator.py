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


def get_expression_keypoints(aligned_kps: np.ndarray, expression: str) -> np.ndarray:
    """
    Applies facial Action Unit keypoint warping for expression-conditioned InstantID ControlNet guidance.
    Keypoints order (5, 2): 0=left eye, 1=right eye, 2=nose tip, 3=left mouth corner, 4=right mouth corner.
    """
    expr_kps = aligned_kps.copy()
    expr = expression.lower().strip()
    
    if expr == "happy":
        # Pull mouth corners up and outward for smile
        expr_kps[3, 1] -= 12.0
        expr_kps[4, 1] -= 12.0
        expr_kps[3, 0] -= 6.0
        expr_kps[4, 0] += 6.0
    elif expr == "sad":
        # Pull mouth corners down, inner brows up
        expr_kps[3, 1] += 14.0
        expr_kps[4, 1] += 14.0
        expr_kps[0, 1] -= 4.0
        expr_kps[1, 1] -= 4.0
    elif expr == "angry":
        # Lower brows, tense mouth
        expr_kps[0, 1] += 8.0
        expr_kps[1, 1] += 8.0
        expr_kps[2, 1] -= 3.0
    elif expr == "fear":
        # Raise brows, open mouth
        expr_kps[0, 1] -= 10.0
        expr_kps[1, 1] -= 10.0
        expr_kps[3, 1] += 10.0
        expr_kps[4, 1] += 10.0
    elif expr == "disgust":
        # Wrinkle nose, raise upper lip
        expr_kps[2, 1] -= 6.0
        expr_kps[3, 1] -= 8.0
        expr_kps[0, 1] += 4.0
    elif expr == "surprise":
        # High brows, wide open mouth
        expr_kps[0, 1] -= 16.0
        expr_kps[1, 1] -= 16.0
        expr_kps[3, 1] += 18.0
        expr_kps[4, 1] += 18.0

    return expr_kps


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
    
    # 1. Transform keypoints to aligned space & apply expression conditioning
    kps_reshaped = np.expand_dims(original_kps, axis=0)
    aligned_kps = cv2.transform(kps_reshaped, M)[0]
    target_kps = get_expression_keypoints(aligned_kps, expression)
    
    # 2. Prepare PIL images
    aligned_rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
    aligned_pil = Image.fromarray(aligned_rgb)
    
    # 3. Draw keypoints conditioning image
    control_image = draw_kps(aligned_pil, target_kps)
    
    # 4. Load Models via Manager
    manager = ModelManager.instance()
    manager.load_models()
    
    # 5. Set up generator seed
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    
    # 6. Run pipeline
    logger.info(f"[REAL INFERENCE] Starting expression={expression}")
    
    # Ensure pipe & image_proj_model are on active execution DEVICE
    exec_device = getattr(manager.pipe, "_execution_device", torch.device(DEVICE))
    if hasattr(manager.pipe, "image_proj_model") and manager.pipe.image_proj_model is not None:
        manager.pipe.image_proj_model.to(device=exec_device, dtype=DTYPE)

    # Temporarily set IP-Adapter scale
    manager.pipe.set_ip_adapter_scale(expr_cfg.identity_weight)
    
    try:
        emb_tensor = torch.from_numpy(face_embedding).unsqueeze(0).to(device=exec_device, dtype=DTYPE)
        
        ctrl_start = [0.0]
        ctrl_end = [1.0]

        logger.info(
            "[INSTANTID] control_guidance_start=%r type=%s",
            ctrl_start,
            type(ctrl_start).__name__,
        )
        logger.info(
            "[INSTANTID] control_guidance_end=%r type=%s",
            ctrl_end,
            type(ctrl_end).__name__,
        )

        logger.info("[INFERENCE] About to call InstantID pipeline")

        output = manager.pipe(
            prompt=expr_cfg.positive_prompt,
            negative_prompt=expr_cfg.negative_prompt,
            image=control_image,
            image_embeds=emb_tensor,
            num_inference_steps=int(expr_cfg.steps),
            guidance_scale=float(expr_cfg.cfg_scale),
            controlnet_conditioning_scale=float(expr_cfg.controlnet_weight),
            control_guidance_start=ctrl_start,
            control_guidance_end=ctrl_end,
            generator=generator,
            height=1024,
            width=1024
        )

        logger.info("[INFERENCE] InstantID pipeline returned successfully")
        
        gen_pil = output.images[0]
        gen_bgr = cv2.cvtColor(np.array(gen_pil), cv2.COLOR_RGB2BGR)
        logger.info(f"[REAL INFERENCE] Finished expression={expression}")
        return gen_bgr
        
    except Exception as e:
        logger.error(f"Error during generative model inference for '{expression}': {e}")
        raise e
