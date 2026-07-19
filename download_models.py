import os
import urllib.request
from pathlib import Path

print("Starting pre-download script for custom ExpID-Diff model pipeline...")

# Create models directory if not exists
Path("models").mkdir(parents=True, exist_ok=True)

# 1. Download MediaPipe Face Landmarker
print("\n=== [1/2] Checking MediaPipe Face Landmarker ===")
landmarker_path = Path("models/face_landmarker.task")
if not landmarker_path.exists():
    try:
        url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
        print(f"Downloading MediaPipe face landmarker from {url}...")
        urllib.request.urlretrieve(url, str(landmarker_path))
        print("MediaPipe landmarker downloaded successfully.")
    except Exception as e:
        print(f"Error downloading MediaPipe landmarker: {e}")
else:
    print(f"MediaPipe landmarker already exists at {landmarker_path}")

# 2. Download FER Emotion Classifier
print("\n=== [2/2] Checking FER Emotion Classifier ===")
try:
    from transformers import pipeline
    from utils.config import FER_MODEL_ID
    import os
    token = os.environ.get("HF_TOKEN", False)
    print(f"Loading FER model pipeline to cache ({FER_MODEL_ID})...")
    pipeline("image-classification", model=FER_MODEL_ID, token=token)
    print("FER model downloaded successfully.")
except Exception as e:
    print(f"Error downloading FER model: {e}")

print("\nAll downloads finished! Custom model training and generation stack is ready.")
