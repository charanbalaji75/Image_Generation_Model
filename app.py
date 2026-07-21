import os
os.environ["GLOG_minloglevel"] = "3"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Monkey-patch transformers.utils to resolve FLAX_WEIGHTS_NAME missing in transformers v5
import transformers.utils
if not hasattr(transformers.utils, "FLAX_WEIGHTS_NAME"):
    transformers.utils.FLAX_WEIGHTS_NAME = "flax_model.msgpack"

import logging
import asyncio
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from api import upload, capture, generate, download, stats
from utils.config import LOG_DIR, DEVICE

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "app.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("expr_gen")

from contextlib import asynccontextmanager

# Background worker queue loop task reference
queue_task = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global queue_task
    logger.info(f"Starting up Synthetic Expression Generator. Inference device: {DEVICE}")
    
    # Initialize and spawn the background asyncio queue loop worker
    from api.generate import queue_loop
    queue_task = asyncio.create_task(queue_loop())
    logger.info("Background queue loop worker task spawned.")

    # Pre-warm heavy generative models in a daemon thread so generation starts instantly
    import threading
    def _prewarm_models():
        try:
            from models.model_manager import ModelManager
            ModelManager.instance().load_models()
        except Exception as e:
            logger.warning(f"Background model pre-warming skipped or interrupted: {e}")

    prewarm_thread = threading.Thread(target=_prewarm_models, daemon=True)
    prewarm_thread.start()
    logger.info("Background model pre-warming daemon thread launched.")

    yield

    if queue_task:
        queue_task.cancel()
        logger.info("Background queue loop worker task stopped.")

app = FastAPI(
    title="Synthetic Facial Expression Generator",
    description="Generates seven identity-preserving facial expressions from a photo for FER dataset augmentation.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Core API Routers
app.include_router(upload.router, tags=["upload"])
app.include_router(capture.router, tags=["capture"])
app.include_router(generate.router, prefix="/api", tags=["generate"])
app.include_router(download.router, prefix="/api", tags=["download"])
app.include_router(stats.router, prefix="/api", tags=["stats"])

# Static mounts for media files and assets
app.mount("/static/uploads", StaticFiles(directory="uploads"), name="uploads")
app.mount("/static/generated", StaticFiles(directory="generated"), name="generated")
app.mount("/static/dataset", StaticFiles(directory="dataset"), name="dataset")

# Serve React static production assets
try:
    app.mount("/assets", StaticFiles(directory="frontend/assets"), name="assets")
except Exception:
    logger.warning("Vite asset folder /assets not found. Make sure frontend is compiled.")

@app.get("/")
async def root():
    """Serves the main frontend React application index page."""
    import os
    index_path = "frontend/index.html"
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {
        "name": "Synthetic Facial Expression Generator",
        "device": DEVICE,
        "docs": "/docs",
        "message": "React build index.html not found. Access endpoints directly or compile frontend."
    }

@app.get("/api/health")
async def health_check():
    """Returns application status, active device, and quality gate configuration thresholds."""
    from config.settings import (
        MIN_INPUT_WIDTH, MIN_INPUT_HEIGHT, MIN_FACE_WIDTH, MIN_FACE_HEIGHT,
        MAX_YAW_DEG, MAX_PITCH_DEG, MAX_ROLL_DEG, SDXL_MODEL_ID, DTYPE, GENERATION_BACKEND
    )
    return {
        "status": "healthy",
        "version": "1.0.0",
        "generation_backend": GENERATION_BACKEND,
        "device": str(DEVICE),
        "dtype": str(DTYPE),
        "sdxl_model_id": str(SDXL_MODEL_ID),
        "quality_gate_thresholds": {
            "min_input_width": MIN_INPUT_WIDTH,
            "min_input_height": MIN_INPUT_HEIGHT,
            "min_face_width": MIN_FACE_WIDTH,
            "min_face_height": MIN_FACE_HEIGHT,
            "max_yaw_deg": MAX_YAW_DEG,
            "max_pitch_deg": MAX_PITCH_DEG,
            "max_roll_deg": MAX_ROLL_DEG,
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True, reload_excludes=["venv"])
