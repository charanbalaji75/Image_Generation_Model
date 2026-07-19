import os
import urllib.request
import cv2
import numpy as np
import onnxruntime as ort
from pathlib import Path

from utils.config import GFPGAN_MODEL_PATH, GFPGAN_ONNX_URL, DEVICE

class FaceRestorer:
    _instance = None

    def __init__(self):
        self.session = None
        self._loaded = False

    @classmethod
    def instance(cls) -> "FaceRestorer":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def download_model(self):
        """Downloads GFPGAN v1.4 ONNX model weights if not already present."""
        if GFPGAN_MODEL_PATH.exists() and GFPGAN_MODEL_PATH.stat().st_size >= 300 * 1024 * 1024:
            return
            
        print(f"GFPGAN: Model weights not found. Downloading from {GFPGAN_ONNX_URL}...")
        GFPGAN_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        
        # Download with a progress counter or simple retriever
        try:
            urllib.request.urlretrieve(GFPGAN_ONNX_URL, str(GFPGAN_MODEL_PATH))
            print("GFPGAN: Download completed.")
        except Exception as e:
            raise IOError(f"Failed to download GFPGAN model: {e}")

    def load(self):
        if self._loaded:
            return
            
        self.download_model()
        
        # Configure ONNX Runtime to use CUDA if device is cuda, otherwise CPU
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if DEVICE == "cuda" else ["CPUExecutionProvider"]
        
        print(f"GFPGAN: Initializing ONNX Runtime session with providers: {providers}")
        self.session = ort.InferenceSession(str(GFPGAN_MODEL_PATH), providers=providers)
        self._loaded = True

    def restore(self, face_image_bgr: np.ndarray) -> np.ndarray:
        """
        Applies GFPGAN to enhance the facial features (eyes, teeth, skin).
        Expects a BGR face crop, and returns an enhanced BGR face crop of the same size.
        """
        self.load()
        
        h, w = face_image_bgr.shape[:2]
        
        # 1. Preprocess: Resize to 512x512, convert BGR to RGB
        resized = cv2.resize(face_image_bgr, (512, 512), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # 2. Normalize to [-1, 1], transpose to CHW, add batch dimension
        normalized = (rgb.astype(np.float32) / 255.0 - 0.5) / 0.5
        input_tensor = np.transpose(normalized, (2, 0, 1))  # (3, 512, 512)
        input_batch = np.expand_dims(input_tensor, axis=0)   # (1, 3, 512, 512)
        
        # 3. ONNX Inference
        input_name = self.session.get_inputs()[0].name
        outputs = self.session.run(None, {input_name: input_batch})
        output_batch = outputs[0]  # (1, 3, 512, 512)
        
        # 4. Postprocess: remove batch, transpose to HWC, denormalize
        output_tensor = np.squeeze(output_batch, axis=0)     # (3, 512, 512)
        output_tensor = np.clip(output_tensor, -1.0, 1.0)
        output_hwc = np.transpose(output_tensor, (1, 2, 0))  # (512, 512, 3)
        denormalized = (output_hwc * 0.5 + 0.5) * 255.0
        restored_rgb = denormalized.astype(np.uint8)
        
        # Convert RGB back to BGR and restore original input dimensions
        restored_bgr = cv2.cvtColor(restored_rgb, cv2.COLOR_RGB2BGR)
        output_resized = cv2.resize(restored_bgr, (w, h), interpolation=cv2.INTER_LANCZOS4)
        
        return output_resized
