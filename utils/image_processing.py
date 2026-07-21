"""
Image processing utilities for EXIF orientation correction and color space conversions.
"""
import io
import cv2
import numpy as np
from PIL import Image, ImageOps

def decode_and_orient_image(image_bytes: bytes) -> np.ndarray:
    """
    Decodes raw image bytes and corrects EXIF orientation tags automatically.
    
    Returns:
        image_bgr: Standard OpenCV BGR format image (H, W, 3) as uint8 numpy array.
    """
    if not image_bytes:
        raise ValueError("Cannot decode empty image byte stream.")
        
    try:
        pil_img = Image.open(io.BytesIO(image_bytes))
        # Automatically apply EXIF orientation transformation (rotates sideways/upside-down photos)
        pil_img = ImageOps.exif_transpose(pil_img)
        
        # Convert to RGB mode if CMYK, RGBA, P, etc.
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")
            
        image_rgb = np.array(pil_img, dtype=np.uint8)
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        return image_bgr
    except Exception as e:
        # Fallback to cv2.imdecode if PIL decoding fails
        npbuf = np.frombuffer(image_bytes, np.uint8)
        image_bgr = cv2.imdecode(npbuf, cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise ValueError(f"Failed to decode image stream: {e}")
        return image_bgr
