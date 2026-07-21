import os
import cv2
import numpy as np
from PIL import Image

from models.face_detector import FaceDetector
from utils.landmark_modifier import modify_landmarks
from legacy_models.stable_diffusion import ExpressionGenerator
from legacy_models.face_restoration import FaceRestorer

# Global cache for face detector to avoid loading overhead on each call
_DETECTOR = None

def get_face_detector() -> FaceDetector:
    global _DETECTOR
    if _DETECTOR is None:
        _DETECTOR = FaceDetector()
    return _DETECTOR

def generate_expression_crop(
    source_bgr: np.ndarray,
    face_embedding: np.ndarray,
    expression: str,
    seed: int = 42,
    num_steps: int = 50
) -> np.ndarray:
    """
    Generates a single facial expression crop using the pretrained face-editing pipeline.
    
    1. Detects landmarks/keypoints on the aligned source crop.
    2. Deforms them geometrically for the target expression to guide ControlNet.
    3. Feeds keypoints, identity embedding, and prompt to the SDXL model.
    4. Restores and enhances the face details using GFPGAN face restoration.
    
    Returns a 1024x1024 BGR image.
    """
    expression = expression.lower().strip()
    if expression == "neutral":
        # Keep neutral face as is, but still run FaceRestorer to ensure texture match
        try:
            restored = FaceRestorer.instance().restore(source_bgr)
            return restored
        except Exception:
            return source_bgr.copy()

    detector = get_face_detector()
    
    # 1. Secondary landmark pass for 468-point mesh
    landmarks = detector.detect_landmarks_mediapipe(source_bgr)
    
    kps = None
    if landmarks is not None and len(landmarks) >= 468:
        # 2. Deform landmarks for target expression
        landmarks_mod = modify_landmarks(landmarks, expression)
        # Extract 5 target keypoints (InsightFace template layout) from 468 mesh
        kps = np.array([
            landmarks_mod[159],  # Left eye center
            landmarks_mod[386],  # Right eye center
            landmarks_mod[4],    # Nose tip
            landmarks_mod[61],   # Left mouth corner
            landmarks_mod[291]   # Right mouth corner
        ], dtype=np.float32)
    else:
        # 3. Fallback: Detect InsightFace face directly on source_bgr and apply manual displacements
        faces = detector.detect(source_bgr)
        if faces:
            face = faces[0]
            kps = face.kps.copy().astype(np.float32)
            
            # Apply geometric shifts directly based on bbox area
            bbox = face.bbox
            sw = bbox[2] - bbox[0]
            sh = bbox[3] - bbox[1]
            
            if expression == "happy":
                kps[3] += np.array([-0.04 * sw, -0.05 * sh])
                kps[4] += np.array([0.04 * sw, -0.05 * sh])
            elif expression == "sad":
                kps[3] += np.array([0.01 * sw, 0.04 * sh])
                kps[4] += np.array([-0.01 * sw, 0.04 * sh])
            elif expression == "angry":
                kps[3] += np.array([0.0, 0.01 * sh])
                kps[4] += np.array([0.0, 0.01 * sh])
            elif expression == "fear":
                kps[3] += np.array([-0.03 * sw, 0.02 * sh])
                kps[4] += np.array([0.03 * sw, 0.02 * sh])
            elif expression == "surprise":
                kps[3] += np.array([0.02 * sw, 0.02 * sh])
                kps[4] += np.array([-0.02 * sw, 0.02 * sh])
            elif expression == "disgust":
                kps[3] += np.array([0.0, 0.02 * sh])
                kps[4] += np.array([0.0, 0.02 * sh])
        else:
            # Complete fallback: use template keypoints in aligned 1024x1024 space
            # and modify them slightly
            kps = np.array([
                [382.0, 506.0],  # left eye
                [642.0, 504.0],  # right eye
                [512.0, 663.0],  # nose
                [408.0, 818.0],  # left mouth
                [616.0, 816.0]   # right mouth
            ], dtype=np.float32)
            
            sw = 300.0
            sh = 300.0
            if expression == "happy":
                kps[3] += np.array([-0.04 * sw, -0.05 * sh])
                kps[4] += np.array([0.04 * sw, -0.05 * sh])
            elif expression == "sad":
                kps[3] += np.array([0.01 * sw, 0.04 * sh])
                kps[4] += np.array([-0.01 * sw, 0.04 * sh])
            elif expression == "fear":
                kps[3] += np.array([-0.03 * sw, 0.02 * sh])
                kps[4] += np.array([0.03 * sw, 0.02 * sh])
            elif expression == "surprise":
                kps[3] += np.array([0.02 * sw, 0.02 * sh])
                kps[4] += np.array([-0.02 * sw, 0.02 * sh])
            elif expression == "disgust":
                kps[3] += np.array([0.0, 0.02 * sh])
                kps[4] += np.array([0.0, 0.02 * sh])

    # 4. Draw the 5 keypoints skeleton expected by ControlNet (InstantID format)
    canvas = np.zeros_like(source_bgr)
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
    for i, (x, y) in enumerate(kps):
        cv2.circle(canvas, (int(x), int(y)), 4, colors[i % len(colors)], -1)
    
    control_image = Image.fromarray(canvas[:, :, ::-1])  # BGR -> RGB

    # 5. Generate target face using SDXL + ControlNet + IP-Adapter
    try:
        gen_pil = ExpressionGenerator.instance().generate(
            face_embedding=face_embedding,
            control_image=control_image,
            expression=expression,
            seed=seed
        )
        gen_bgr = cv2.cvtColor(np.array(gen_pil), cv2.COLOR_RGB2BGR)
    except Exception as e:
        print(f"Error during generative model inference: {e}. Falling back to source image.")
        gen_bgr = source_bgr.copy()

    # 6. Enhance generated face features (skin, teeth, eyes) via GFPGAN
    try:
        restored_bgr = FaceRestorer.instance().restore(gen_bgr)
    except Exception as e:
        print(f"Error during FaceRestorer: {e}. Returning raw generated face crop.")
        restored_bgr = gen_bgr

    # Resize to standard size (1024x1024)
    out = cv2.resize(restored_bgr, (1024, 1024), interpolation=cv2.INTER_LANCZOS4)
    return out
