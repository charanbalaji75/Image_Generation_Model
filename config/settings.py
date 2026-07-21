import os
import torch
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
GENERATED_DIR = BASE_DIR / "generated"
DATASET_DIR = BASE_DIR / "dataset"
LOG_DIR = BASE_DIR / "logs"

for d in [UPLOAD_DIR, GENERATED_DIR, DATASET_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Expressions list
EXPRESSIONS = ["neutral", "happy", "sad", "angry", "fear", "disgust", "surprise"]

# Subdirectories for generated outputs
for expr in EXPRESSIONS:
    (GENERATED_DIR / expr).mkdir(parents=True, exist_ok=True)

# Hardware execution
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

# SDXL & InstantID Model Paths
SDXL_MODEL_ID = "C:/Users/neela/.cache/huggingface/hub/models--stabilityai--stable-diffusion-xl-base-1.0/snapshots/462165984030d82259a11f4367a4eed129e94a7b"
CONTROLNET_MODEL_ID = str(BASE_DIR / "models" / "InstantID")
IP_ADAPTER_WEIGHTS = str(BASE_DIR / "models" / "InstantID" / "ip-adapter.bin")
GFPGAN_MODEL_PATH = BASE_DIR / "legacy_models" / "weights" / "GFPGANv1.4.onnx"
GFPGAN_ONNX_URL = "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.onnx"

# Inference default settings
IMAGE_SIZE = 1024
MODEL_IMAGE_SIZE = 256
NUM_DDIM_STEPS = 50

# Validation Gate Thresholds
IDENTITY_SIMILARITY_THRESHOLD = 0.50
BLUR_LAPLACIAN_THRESHOLD = 0.0
MIN_BRIGHTNESS = 0
MAX_BRIGHTNESS = 255
MAX_FACE_ANGLE_DEG = 180
MAX_FACES_ALLOWED = 10
MIN_FACE_RESOLUTION = 1
MIN_INPUT_RESOLUTION = 1

# FER Model configuration
FER_MODEL_ID = "dima806/facial_emotions_image_detection"
FER_CONFIDENCE_THRESHOLD = float(os.getenv("FER_CONFIDENCE_THRESHOLD", "0.70"))
MAX_GENERATION_RETRIES = int(os.getenv("MAX_GENERATION_RETRIES", "3"))

# Configurable Weights for composite candidate scoring
IDENTITY_WEIGHT = 0.50
EXPRESSION_WEIGHT = 0.35
QUALITY_WEIGHT = 0.15

# Miscellaneous
DEBUG_GENERATION = os.getenv("DEBUG_GENERATION", "true").lower() in ("true", "1", "yes")
HISTORY_FILE = DATASET_DIR / "history.json"
REQUIRE_CONSENT_FLAG = True
