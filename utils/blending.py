import cv2
import numpy as np

# Specific MediaPipe FaceMesh outline contour indices (excl. forehead/ears/hair regions)
FACIAL_OUTLINE_INDICES = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
    400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21,
    54, 103, 67, 109
]

def preserve_background(
    image_bgr: np.ndarray,
    final_restored_bgr: np.ndarray,
    landmarks_orig: np.ndarray | None,
    M: np.ndarray
) -> np.ndarray:
    """
    Blends the generated and restored face crop back onto the original image.
    
    Args:
        image_bgr: The original input image (H_orig, W_orig, 3).
        final_restored_bgr: The face crop after expression generation and restoration (1024, 1024, 3).
        landmarks_orig: The original 468 facial landmarks in the original image coordinate space, or None.
        M: The 2x3 affine matrix used to align/crop the original face to the 1024x1024 workspace.
    
    Returns:
        blended_bgr: The original image with the new face seamlessly blended back in.
    """
    # Sanity checks and assertions for compatible BGR layouts
    assert isinstance(image_bgr, np.ndarray), "image_bgr must be a numpy array"
    assert isinstance(final_restored_bgr, np.ndarray), "final_restored_bgr must be a numpy array"
    assert image_bgr.ndim == 3 and image_bgr.shape[2] == 3, "image_bgr must be HxWx3 BGR format"
    assert final_restored_bgr.ndim == 3 and final_restored_bgr.shape[2] == 3, "final_restored_bgr must be HxWx3 BGR format"
    
    h_orig, w_orig = image_bgr.shape[:2]
    
    # 1. Compute inverse affine transform matrix
    M_inv = cv2.invertAffineTransform(M)
    
    # 2. Warp the restored face back to the original image coordinate space
    warped_face = cv2.warpAffine(
        final_restored_bgr,
        M_inv,
        (w_orig, h_orig),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )
    
    # 3. Create the face mask in the original image space
    mask = np.zeros((h_orig, w_orig), dtype=np.uint8)
    
    if landmarks_orig is not None and len(landmarks_orig) >= 454:
        # Use specific facial outline contour landmarks for convex hull (prevents rectangular boundaries)
        outline_pts = landmarks_orig[FACIAL_OUTLINE_INDICES]
        hull = cv2.convexHull(outline_pts.astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 255)
        
        # Calculate dynamic scaling based on face width
        face_width = np.linalg.norm(landmarks_orig[234] - landmarks_orig[454])
    else:
        # Fallback: Draw a smooth feathered oval mask in aligned space and warp it back
        h_crop, w_crop = final_restored_bgr.shape[:2]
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
        # Erode slightly to ensure clean blend within borders
        kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        mask = cv2.erode(mask_warped, kernel_erode, iterations=2)
        
        # Estimate face width from the bounding box of the warped mask
        coords = np.argwhere(mask > 0)
        if len(coords) > 0:
            ymin, xmin = coords.min(axis=0)
            ymax, xmax = coords.max(axis=0)
            face_width = xmax - xmin
        else:
            face_width = min(w_orig, h_orig) * 0.3
            
    # 4. Color Matching: match mean/std of warped face to original image inside the mask in Lab space
    mask_indices = np.where(mask > 0)
    if len(mask_indices[0]) > 0:
        # Convert warped_face and image_bgr to Lab color space
        warped_lab = cv2.cvtColor(warped_face, cv2.COLOR_BGR2Lab).astype(np.float32)
        image_lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
        
        for c in range(3):
            src_pixels = warped_lab[mask_indices[0], mask_indices[1], c]
            dst_pixels = image_lab[mask_indices[0], mask_indices[1], c]
            
            src_mean = np.mean(src_pixels)
            src_std = np.std(src_pixels) + 1e-6
            
            dst_mean = np.mean(dst_pixels)
            dst_std = np.std(dst_pixels)
            
            # Clamp the standard deviation ratio to prevent extreme contrast changes
            ratio = np.clip(dst_std / src_std, 0.5, 1.5)
            
            # Transfer colors: (x - src_mean) * ratio + dst_mean
            corrected_channel = (warped_lab[:, :, c] - src_mean) * ratio + dst_mean
            warped_lab[:, :, c] = np.clip(corrected_channel, 0, 255)
            
        # Convert back to BGR
        corrected_bgr = cv2.cvtColor(warped_lab.astype(np.uint8), cv2.COLOR_Lab2BGR)
        
        # Soft blend color correction with original warped face (70% corrected, 30% original)
        # to preserve generated texture details
        warped_face = cv2.addWeighted(corrected_bgr, 0.7, warped_face, 0.3, 0.0)

    # 5. Dilate the mask to cover slightly more transition area (e.g. forehead)
    dilation_size = int(face_width * 0.05)
    if dilation_size > 0:
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation_size * 2 + 1, dilation_size * 2 + 1))
        mask = cv2.dilate(mask, kernel_dilate)
        
    # 6. Feather the mask using Gaussian blur to avoid hard boundary edges
    blur_size = int(face_width * 0.12)
    if blur_size > 0:
        # Ensure kernel size is odd
        blur_size = blur_size if blur_size % 2 == 1 else blur_size + 1
        mask_blurred = cv2.GaussianBlur(mask, (blur_size, blur_size), 0)
    else:
        mask_blurred = mask
        
    # 7. Perform Alpha Blending
    alpha = mask_blurred.astype(np.float32) / 255.0
    alpha = np.expand_dims(alpha, axis=2)  # Shape (H, W, 1)
    
    blended = image_bgr.astype(np.float32) * (1.0 - alpha) + warped_face.astype(np.float32) * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)
