import os
import torch
from pathlib import Path
from dotenv import load_dotenv

# Silence MediaPipe glog & ABSL C++ warning messages before any library imports
os.environ["GLOG_minloglevel"] = "3"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_logtostderr"] = "0"
os.environ["GLOG_stderrthreshold"] = "3"
os.environ.pop("HF_TOKEN", None)

try:
    import absl.logging
    absl.logging.set_verbosity(absl.logging.ERROR)
except Exception:
    pass

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables from .env if present
load_dotenv(BASE_DIR / ".env")

UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", str(BASE_DIR / "uploads")))
GENERATED_DIR = Path(os.getenv("OUTPUT_DIR", str(BASE_DIR / "generated")))
DATASET_DIR = Path(os.getenv("DATASET_DIR", str(BASE_DIR / "dataset")))
LOG_DIR = Path(os.getenv("LOG_DIR", str(BASE_DIR / "logs")))

for d in [UPLOAD_DIR, GENERATED_DIR, DATASET_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Target Facial Expressions
EXPRESSIONS = ["neutral", "happy", "sad", "angry", "fear", "disgust", "surprise"]
for expr in EXPRESSIONS:
    (GENERATED_DIR / expr).mkdir(parents=True, exist_ok=True)

# Hardware execution detection
req_device = os.getenv("DEVICE", "auto").lower().strip()
if req_device == "cuda" or (req_device == "auto" and torch.cuda.is_available()):
    DEVICE = "cuda"
elif req_device == "mps" or (req_device == "auto" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
    DEVICE = "mps"
else:
    DEVICE = "cpu"

if DEVICE in ("cuda", "mps"):
    DTYPE = torch.float16
else:
    DTYPE = torch.float32

# Model Strategy Selection: identity_pretrained (default) or expid_diff
GENERATION_BACKEND = os.getenv("GENERATION_BACKEND", "identity_pretrained").lower().strip()
EXPID_CHECKPOINT = os.getenv("EXPID_CHECKPOINT", "").strip()

# SDXL & InstantID Model Configuration
# Fallback to local HuggingFace cache snapshot if present, otherwise default model repo ID
default_sdxl_id = "stabilityai/stable-diffusion-xl-base-1.0"
local_hf_cache = Path.home() / ".cache" / "huggingface" / "hub" / "models--stabilityai--stable-diffusion-xl-base-1.0" / "snapshots" / "462165984030d82259a11f4367a4eed129e94a7b"
if local_hf_cache.exists():
    default_sdxl_id = str(local_hf_cache)

SDXL_MODEL_ID = os.getenv("SDXL_MODEL_ID", default_sdxl_id)
CONTROLNET_MODEL_ID = os.getenv("CONTROLNET_MODEL_ID", str(BASE_DIR / "models" / "InstantID"))
IP_ADAPTER_WEIGHTS = os.getenv("IP_ADAPTER_WEIGHTS", str(BASE_DIR / "models" / "InstantID" / "ip-adapter.bin"))
GFPGAN_MODEL_PATH = Path(os.getenv("GFPGAN_MODEL_PATH", str(BASE_DIR / "legacy_models" / "weights" / "GFPGANv1.4.onnx")))
GFPGAN_ONNX_URL = "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.onnx"

# Inference Defaults
IMAGE_SIZE = 1024
MODEL_IMAGE_SIZE = 256
NUM_DDIM_STEPS = 50

# Canonical Quality Gate Thresholds
MIN_INPUT_WIDTH = int(os.getenv("MIN_INPUT_WIDTH", "256"))
MIN_INPUT_HEIGHT = int(os.getenv("MIN_INPUT_HEIGHT", "256"))
MIN_FACE_WIDTH = int(os.getenv("MIN_FACE_WIDTH", "128"))
MIN_FACE_HEIGHT = int(os.getenv("MIN_FACE_HEIGHT", "128"))

MAX_YAW_DEG = float(os.getenv("MAX_YAW_DEG", "35.0"))
MAX_PITCH_DEG = float(os.getenv("MAX_PITCH_DEG", "35.0"))
MAX_ROLL_DEG = float(os.getenv("MAX_ROLL_DEG", "35.0"))

IDENTITY_SIMILARITY_THRESHOLD = float(os.getenv("IDENTITY_SIMILARITY_THRESHOLD", "0.50"))
BLUR_LAPLACIAN_THRESHOLD = float(os.getenv("BLUR_LAPLACIAN_THRESHOLD", "0.0"))
MIN_BRIGHTNESS = int(os.getenv("MIN_BRIGHTNESS", "0"))
MAX_BRIGHTNESS = int(os.getenv("MAX_BRIGHTNESS", "255"))
MAX_FACE_ANGLE_DEG = float(os.getenv("MAX_FACE_ANGLE_DEG", "35.0"))
MAX_FACES_ALLOWED = int(os.getenv("MAX_FACES_ALLOWED", "1"))
MIN_FACE_RESOLUTION = MIN_FACE_WIDTH
MIN_INPUT_RESOLUTION = MIN_INPUT_WIDTH

# FER Classifier
FER_MODEL_ID = os.getenv("FER_MODEL_ID", "dima806/facial_emotions_image_detection")
FER_CONFIDENCE_THRESHOLD = float(os.getenv("FER_CONFIDENCE_THRESHOLD", "0.70"))
MAX_GENERATION_RETRIES = int(os.getenv("MAX_GENERATION_RETRIES", "3"))

# Candidate Composite Score Weights
IDENTITY_WEIGHT = float(os.getenv("IDENTITY_WEIGHT", "0.50"))
EXPRESSION_WEIGHT = float(os.getenv("EXPRESSION_WEIGHT", "0.35"))
QUALITY_WEIGHT = float(os.getenv("QUALITY_WEIGHT", "0.15"))

# App Settings
DEBUG_GENERATION = os.getenv("DEBUG_GENERATION", "true").lower() in ("true", "1", "yes")
HISTORY_FILE = DATASET_DIR / "history.json"
REQUIRE_CONSENT_FLAG = os.getenv("REQUIRE_CONSENT", "true").lower() in ("true", "1", "yes")
