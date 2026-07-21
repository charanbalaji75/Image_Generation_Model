
import os
import sys
import time
import urllib.request
from pathlib import Path

# Fix Windows DLL / OpenMP issue
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Disable invalid HF token to prevent 401 authorization issues on public repos
os.environ.pop("HF_TOKEN", None)

# Monkey-patch transformers.utils for FLAX_WEIGHTS_NAME if using transformers v5
import transformers.utils
if not hasattr(transformers.utils, "FLAX_WEIGHTS_NAME"):
    transformers.utils.FLAX_WEIGHTS_NAME = "flax_model.msgpack"

print("=" * 70)
print("  SYNTHETIC EXPRESSION GENERATOR — MODEL PRELOAD & VERIFICATION")
print("=" * 70)

print("\n[Step 1/4] Checking MediaPipe Face Landmarker...")
landmarker_path = Path("models/face_landmarker.task")
if not landmarker_path.exists():
    landmarker_path.parent.mkdir(parents=True, exist_ok=True)
    url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    print(f"  - Downloading face_landmarker.task from Google Storage...")
    try:
        urllib.request.urlretrieve(url, str(landmarker_path))
        print("  - MediaPipe face landmarker downloaded successfully.")
    except Exception as e:
        print(f"  - Error downloading MediaPipe face landmarker: {e}")
else:
    print(f"  - MediaPipe face landmarker already exists at '{landmarker_path}'")

print("\n[Step 2/4] Initializing InsightFace FaceAnalysis (antelopev2)...")
try:
    from models.model_manager import ModelManager
    manager = ModelManager.instance()
    t0 = time.time()
    manager.load_face_analysis()
    print(f"  - InsightFace initialized in {time.time() - t0:.2f} seconds.")
except Exception as e:
    print(f"  - Error initializing InsightFace: {e}")

print("\n[Step 3/4] Pre-loading SDXL Base + InstantID ControlNet + IP-Adapter Stack...")
try:
    t0 = time.time()
    manager.load_models()
    print(f"  - Full generative model stack loaded in {time.time() - t0:.2f} seconds.")
except Exception as e:
    print(f"  - Error loading generative model stack: {e}")

print("\n[Step 4/4] Verifying Pipeline Components...")
status = {
    "InsightFace (FaceAnalysis)": manager.face_analysis is not None,
    "SDXL + InstantID Pipeline": manager.pipe is not None,
    "FER Emotion Classifier": manager.fer_classifier is not None,
    "MediaPipe Landmarker": landmarker_path.exists(),
}

print("\nModel Status Report:")
all_ok = True
for comp, ok in status.items():
    icon = "[OK]" if ok else "[FAILED]"
    if not ok:
        all_ok = False
    print(f"  {icon} {comp}")

print("\n" + "=" * 70)
if all_ok:
    print("ALL MODELS PRELOADED AND VERIFIED SUCCESSFULLY!")
    print("You can now run 'python main.py' for instant inference.")
else:
    print("SOME MODELS FAILED TO LOAD. Check errors above.")
print("=" * 70)
