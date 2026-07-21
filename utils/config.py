"""
Central configuration for the Synthetic Facial Expression Generator.
All tunable parameters live here so nothing is hardcoded deep in the pipeline.
"""
import os
import torch
from pathlib import Path

# Remove invalid HF token from environment to avoid 401 authentication errors on public repos
os.environ.pop("HF_TOKEN", None)

# Silence MediaPipe glog & ABSL C++ warning messages
os.environ["GLOG_minloglevel"] = "3"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_logtostderr"] = "0"
os.environ["GLOG_stderrthreshold"] = "3"

try:
    import absl.logging
    absl.logging.set_verbosity(absl.logging.ERROR)
except Exception:
    pass


BASE_DIR = Path(__file__).resolve().parent.parent

UPLOAD_DIR = BASE_DIR / "uploads"
GENERATED_DIR = BASE_DIR / "generated"
DATASET_DIR = BASE_DIR / "dataset"
LOG_DIR = BASE_DIR / "logs"

for d in [UPLOAD_DIR, GENERATED_DIR, DATASET_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

EXPRESSIONS = ["happy", "sad", "angry", "fear", "surprise", "disgust", "neutral"]

for expr in EXPRESSIONS:
    (GENERATED_DIR / expr).mkdir(parents=True, exist_ok=True)

# ---- Device / precision ----
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

# ---- ExpID-Diff Model Paths ----
EXPID_DIFF_CHECKPOINT = BASE_DIR / "models" / "checkpoints" / "expid_diff_best.pt"
AUTOENCODER_CHECKPOINT = BASE_DIR / "models" / "checkpoints" / "autoencoder" / "autoencoder_best.pt"

# ---- Pretrained SDXL & Face Restoration Stack ----
SDXL_MODEL_ID = "C:/Users/neela/.cache/huggingface/hub/models--stabilityai--stable-diffusion-xl-base-1.0/snapshots/462165984030d82259a11f4367a4eed129e94a7b"
CONTROLNET_MODEL_ID = str(BASE_DIR / "models" / "InstantID")
IP_ADAPTER_REPO = "h94/IP-Adapter-FaceID"
IP_ADAPTER_WEIGHTS = "ip-adapter-faceid_sdxl.bin"
IDENTITY_STRENGTH = 0.8
COMPILE_UNET = False
GFPGAN_MODEL_PATH = BASE_DIR / "legacy_models" / "weights" / "GFPGANv1.4.onnx"
GFPGAN_ONNX_URL = "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.onnx"
IDENTITY_SIMILARITY_THRESHOLD = 0.60

# ---- Generation defaults ----
IMAGE_SIZE = 1024          # Output image size (upscaled from model internal 256)
MODEL_IMAGE_SIZE = 256     # Internal resolution that ExpID-Diff operates on
NUM_DDIM_STEPS = 50        # Number of DDIM reverse diffusion steps

# ---- VRAM Batch Mode for inference ----
# Options: "sequential" (least VRAM), "micro" (moderate), "full" (most VRAM)
VRAM_BATCH_MODE = os.getenv("VRAM_BATCH_MODE", "sequential")
MICRO_BATCH_SIZE = int(os.getenv("MICRO_BATCH_SIZE", "2"))

# ---- Quality-check thresholds ----
BLUR_LAPLACIAN_THRESHOLD = 0.0      # below this variance => too blurry
MIN_BRIGHTNESS = 0                  # 0-255 mean brightness floor
MAX_BRIGHTNESS = 255                # ceiling (overexposed)
MAX_FACE_ANGLE_DEG = 180            # yaw/pitch threshold
MAX_FACES_ALLOWED = 10              # max faces allowed
MIN_FACE_RESOLUTION = 1             # face crop minimum size
MIN_INPUT_RESOLUTION = 1            # input image minimum size

# ---- FER Model ----
FER_MODEL_ID = "dima806/facial_emotions_image_detection"
FER_CONFIDENCE_THRESHOLD = float(os.getenv("FER_CONFIDENCE_THRESHOLD", "0.70"))
MAX_GENERATION_RETRIES = int(os.getenv("MAX_GENERATION_RETRIES", "3"))

# ---- Debug generation stage-by-stage outputs ----
DEBUG_GENERATION = os.getenv("DEBUG_GENERATION", "true").lower() in ("true", "1", "yes")

HISTORY_FILE = DATASET_DIR / "history.json"



# ---- Consent / responsible-use flag ----
# The API rejects generation requests unless the caller explicitly confirms
# they have the right to use the uploaded face (their own photo, or explicit
# consent from the subject). See api/upload.py.
REQUIRE_CONSENT_FLAG = True
