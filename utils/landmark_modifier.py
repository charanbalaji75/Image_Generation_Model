import numpy as np

def modify_landmarks(pts: np.ndarray, expression: str) -> np.ndarray:
    """
    Geometrically warps facial keypoints (MediaPipe 468-point mesh)
    to match the targeted emotion expression. The shifts are scaled by 
    the bounding box width and height to remain subject-invariant.
    """
    if pts is None or len(pts) < 468:
        return pts
        
    pts_mod = pts.copy()
    
    # Bounding dimensions for normalizing displacements
    # Landmark 234 is left cheek boundary, 454 is right cheek boundary
    face_width = np.linalg.norm(pts[234] - pts[454])
    # Landmark 10 is forehead top, 152 is chin bottom
    face_height = np.linalg.norm(pts[10] - pts[152])
    
    sh = face_height
    sw = face_width

    # Key landmark groups
    left_brow = [70, 63, 105, 66, 107]
    right_brow = [300, 293, 334, 296, 336]
    left_inner_brow = 70
    right_inner_brow = 300
    
    left_eye_upper = [159, 160, 161, 158, 157]
    left_eye_lower = [145, 144, 153, 154, 163]
    right_eye_upper = [386, 387, 388, 385, 384]
    right_eye_lower = [374, 373, 380, 381, 382]
    
    mouth_left = 61
    mouth_right = 291
    upper_lip = [0, 37, 39, 40, 185, 267, 269, 270, 409]
    lower_lip = [17, 84, 91, 146, 181, 314, 321, 375, 405]
    nose_wrinkle = [1, 2, 98, 327, 168, 6, 197, 195]

    if expression == "happy":
        # Pull mouth corners up and out (smile)
        pts_mod[mouth_left] += np.array([-0.04 * sw, -0.05 * sh])
        pts_mod[mouth_right] += np.array([0.04 * sw, -0.05 * sh])
        
        # Gently lift lower lip up, push upper lip up slightly
        for idx in lower_lip:
            pts_mod[idx] += np.array([0.0, -0.02 * sh])
        for idx in upper_lip:
            pts_mod[idx] += np.array([0.0, -0.01 * sh])
            
        # Squint eyes slightly
        for idx in left_eye_upper + right_eye_upper:
            pts_mod[idx] += np.array([0.0, 0.01 * sh])
        for idx in left_eye_lower + right_eye_lower:
            pts_mod[idx] += np.array([0.0, -0.01 * sh])
            
    elif expression == "sad":
        # Pull mouth corners down
        pts_mod[mouth_left] += np.array([0.01 * sw, 0.04 * sh])
        pts_mod[mouth_right] += np.array([-0.01 * sw, 0.04 * sh])
        
        # Pull inner eyebrows up and together
        pts_mod[left_inner_brow] += np.array([0.02 * sw, -0.04 * sh])
        pts_mod[right_inner_brow] += np.array([-0.02 * sw, -0.04 * sh])
        pts_mod[63] += np.array([0.01 * sw, -0.03 * sh])
        pts_mod[293] += np.array([-0.01 * sw, -0.03 * sh])
        
        # Drop upper eyelids slightly
        for idx in left_eye_upper + right_eye_upper:
            pts_mod[idx] += np.array([0.0, 0.01 * sh])
            
    elif expression == "angry":
        # Furrow brows down and together
        for idx in left_brow:
            pts_mod[idx] += np.array([0.02 * sw, 0.04 * sh])
        for idx in right_brow:
            pts_mod[idx] += np.array([-0.02 * sw, 0.04 * sh])
            
        # Compress mouth
        for idx in upper_lip:
            pts_mod[idx] += np.array([0.0, 0.015 * sh])
        for idx in lower_lip:
            pts_mod[idx] += np.array([0.0, -0.015 * sh])
            
    elif expression == "fear":
        # Raise eyebrows and pull together
        for idx in left_brow:
            pts_mod[idx] += np.array([0.01 * sw, -0.03 * sh])
        for idx in right_brow:
            pts_mod[idx] += np.array([-0.01 * sw, -0.03 * sh])
            
        # Widen eyes
        for idx in left_eye_upper + right_eye_upper:
            pts_mod[idx] += np.array([0.0, -0.02 * sh])
        for idx in left_eye_lower + right_eye_lower:
            pts_mod[idx] += np.array([0.0, 0.02 * sh])
            
        # Pull mouth corners out and drop jaw slightly
        pts_mod[mouth_left] += np.array([-0.03 * sw, 0.02 * sh])
        pts_mod[mouth_right] += np.array([0.03 * sw, 0.02 * sh])
        for idx in lower_lip:
            pts_mod[idx] += np.array([0.0, 0.03 * sh])
            
    elif expression == "surprise":
        # Raise eyebrows high
        for idx in left_brow:
            pts_mod[idx] += np.array([0.0, -0.06 * sh])
        for idx in right_brow:
            pts_mod[idx] += np.array([0.0, -0.06 * sh])
            
        # Widen eyes
        for idx in left_eye_upper + right_eye_upper:
            pts_mod[idx] += np.array([0.0, -0.025 * sh])
        for idx in left_eye_lower + right_eye_lower:
            pts_mod[idx] += np.array([0.0, 0.025 * sh])
            
        # Drop jaw for open mouth, squeeze mouth width slightly
        pts_mod[mouth_left] += np.array([0.02 * sw, 0.02 * sh])
        pts_mod[mouth_right] += np.array([-0.02 * sw, 0.02 * sh])
        for idx in lower_lip:
            pts_mod[idx] += np.array([0.0, 0.07 * sh])
        for idx in upper_lip:
            pts_mod[idx] += np.array([0.0, -0.01 * sh])
            
    elif expression == "disgust":
        # Lower eyebrows
        for idx in left_brow:
            pts_mod[idx] += np.array([0.0, 0.025 * sh])
        for idx in right_brow:
            pts_mod[idx] += np.array([0.0, 0.025 * sh])
            
        # Wrinkle nose bridge
        for idx in nose_wrinkle:
            pts_mod[idx] += np.array([0.0, -0.03 * sh])
            
        # Raise upper lip, turn down corners
        for idx in upper_lip:
            pts_mod[idx] += np.array([0.0, -0.025 * sh])
        pts_mod[mouth_left] += np.array([0.0, 0.02 * sh])
        pts_mod[mouth_right] += np.array([0.0, 0.02 * sh])
        
    # Assertions checking for NaNs, infinites, or extreme errors
    assert not np.isnan(pts_mod).any(), "NaN values found in modified landmarks"
    assert np.isfinite(pts_mod).all(), "Non-finite values found in modified landmarks"
    
    # Dynamic clamp using max coordinates from original pts with safety buffer
    max_orig_x = np.max(pts[:, 0])
    max_orig_y = np.max(pts[:, 1])
    width_limit = max(1024.0, max_orig_x + 50)
    height_limit = max(1024.0, max_orig_y + 50)
    
    pts_mod[:, 0] = np.clip(pts_mod[:, 0], 0, width_limit - 1)
    pts_mod[:, 1] = np.clip(pts_mod[:, 1], 0, height_limit - 1)
    
    return pts_mod

# Selected stable subset of MediaPipe landmarks for TPS control points
SUBSET_LANDMARKS = [
    # Face boundary anchors (fixed to prevent background distortion)
    10, 152, 234, 454, 127, 356, 58, 288, 136, 365, 172, 397, 150, 379, 176, 400,
    # Eyebrows (left and right)
    70, 105, 107, 300, 334, 336,
    # Eyes (left and right)
    33, 133, 159, 145, 263, 362, 386, 374,
    # Nose (bridge and tip)
    1, 4, 168, 197,
    # Mouth (outer corners, outline and inner lips)
    61, 291, 0, 17, 78, 308, 13, 14
]

# Globally cache face detector to avoid loading overhead
_DETECTOR_CACHE = None

def warp_face_image(image_bgr: np.ndarray, expression: str, detector=None) -> np.ndarray:
    expression = expression.lower().strip()
    if expression == "neutral":
        return image_bgr
        
    global _DETECTOR_CACHE
    if detector is None:
        if _DETECTOR_CACHE is None:
            from models.face_detector import FaceDetector
            _DETECTOR_CACHE = FaceDetector()
        detector = _DETECTOR_CACHE
        
    pts = detector.detect_landmarks_mediapipe(image_bgr)
    if pts is None or len(pts) < 468:
        return image_bgr
        
    pts_mod = modify_landmarks(pts, expression)
    
    try:
        tps = cv2.createThinPlateSplineShapeTransformer()
        
        # Extract subset of landmarks for stable warping
        pts_sub = pts[SUBSET_LANDMARKS]
        pts_mod_sub = pts_mod[SUBSET_LANDMARKS]
        
        num_pts = len(pts_sub)
        matches = [cv2.DMatch(i, i, 0.0) for i in range(num_pts)]
        
        # Reshape to (1, N, 2)
        # Note: estimateTransformation parameters direction is (target_landmarks, source_landmarks)
        # for backward mapping in cv2 ShapeTransformer
        src_pts = pts_sub.reshape(1, -1, 2).astype(np.float32)
        dst_pts = pts_mod_sub.reshape(1, -1, 2).astype(np.float32)
        
        tps.estimateTransformation(dst_pts, src_pts, matches)
        warped = tps.warpImage(image_bgr)
        
        # Verify warped image is not corrupted (e.g. all black pixels or empty)
        # Check if the average brightness of the face area is excessively low
        if warped is None or np.mean(warped) < 5.0:
            return image_bgr
            
        return warped
    except Exception as e:
        return image_bgr

