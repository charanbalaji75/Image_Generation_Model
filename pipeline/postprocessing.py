import cv2
import numpy as np
import logging

from utils.blending import FACIAL_OUTLINE_INDICES

logger = logging.getLogger("expr_gen.postprocessing")

def blend_face_to_original(
    original_bgr: np.ndarray,
    generated_face_bgr: np.ndarray,
    landmarks_orig: np.ndarray | None,
    M: np.ndarray
) -> np.ndarray:
    """
    Blends the generated 1024x1024 face crop back onto the original background.
    
    Args:
        original_bgr: Original uploaded image (H_orig, W_orig, 3).
        generated_face_bgr: Generated face crop (1024, 1024, 3).
        landmarks_orig: Facial landmarks in original coordinate space, or None.
        M: 2x3 affine matrix used for alignment.
        
    Returns:
        blended_bgr: Final image with expression face blended back.
    """
    h_orig, w_orig = original_bgr.shape[:2]
    
    # 1. Compute inverse affine transform matrix
    M_inv = cv2.invertAffineTransform(M)
    
    # 2. Warp the generated face back to original coordinates
    warped_face = cv2.warpAffine(
        generated_face_bgr,
        M_inv,
        (w_orig, h_orig),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )
    
    # 3. Create facial mask
    mask = np.zeros((h_orig, w_orig), dtype=np.uint8)
    
    if landmarks_orig is not None and len(landmarks_orig) >= 454:
        # Use specific facial outline contour landmarks for convex hull
        outline_pts = landmarks_orig[FACIAL_OUTLINE_INDICES]
        hull = cv2.convexHull(outline_pts.astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 255)
        face_width = np.linalg.norm(landmarks_orig[234] - landmarks_orig[454])
    else:
        # Fallback: Draw a smooth oval mask in aligned space and warp it back
        h_crop, w_crop = generated_face_bgr.shape[:2]
        mask_aligned = np.zeros((h_crop, w_crop), dtype=np.uint8)
        center = (w_crop // 2, h_crop // 2)
        axes = (int(w_crop * 0.35), int(h_crop * 0.45))
        cv2.ellipse(mask_aligned, center, axes, 0, 0, 360, 255, -1)
        
        mask_warped = cv2.warpAffine(
            mask_aligned,
            M_inv,
            (w_orig, h_orig),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )
        kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        mask = cv2.erode(mask_warped, kernel_erode, iterations=2)
        
        coords = np.argwhere(mask > 0)
        if len(coords) > 0:
            ymin, xmin = coords.min(axis=0)
            ymax, xmax = coords.max(axis=0)
            face_width = xmax - xmin
        else:
            face_width = min(w_orig, h_orig) * 0.3
            
    # 4. Color Matching in Lab space
    mask_indices = np.where(mask > 0)
    if len(mask_indices[0]) > 0:
        warped_lab = cv2.cvtColor(warped_face, cv2.COLOR_BGR2Lab).astype(np.float32)
        image_lab = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
        
        for c in range(3):
            src_pixels = warped_lab[mask_indices[0], mask_indices[1], c]
            dst_pixels = image_lab[mask_indices[0], mask_indices[1], c]
            
            src_mean = np.mean(src_pixels)
            src_std = np.std(src_pixels) + 1e-6
            
            dst_mean = np.mean(dst_pixels)
            dst_std = np.std(dst_pixels)
            
            ratio = np.clip(dst_std / src_std, 0.5, 1.5)
            corrected_channel = (warped_lab[:, :, c] - src_mean) * ratio + dst_mean
            warped_lab[:, :, c] = np.clip(corrected_channel, 0, 255)
            
        corrected_bgr = cv2.cvtColor(warped_lab.astype(np.uint8), cv2.COLOR_Lab2BGR)
        # Soft blend color correction with original warped face (70% corrected, 30% original)
        warped_face = cv2.addWeighted(corrected_bgr, 0.7, warped_face, 0.3, 0.0)

    # 5. Dilate the mask slightly
    dilation_size = int(face_width * 0.05)
    if dilation_size > 0:
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation_size * 2 + 1, dilation_size * 2 + 1))
        mask = cv2.dilate(mask, kernel_dilate)
        
    # 6. Feather the mask using Gaussian blur
    blur_size = int(face_width * 0.12)
    if blur_size > 0:
        blur_size = blur_size if blur_size % 2 == 1 else blur_size + 1
        mask_blurred = cv2.GaussianBlur(mask, (blur_size, blur_size), 0)
    else:
        mask_blurred = mask
        
    # 7. Alpha Blend
    alpha = mask_blurred.astype(np.float32) / 255.0
    alpha = np.expand_dims(alpha, axis=2) # (H, W, 1)
    
    blended = original_bgr.astype(np.float32) * (1.0 - alpha) + warped_face.astype(np.float32) * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)
