import json
import zipfile
import logging
from pathlib import Path
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, JSONResponse

from utils.config import GENERATED_DIR, DATASET_DIR, EXPRESSIONS
from services.history_service import HistoryService
from services.dataset_service import DatasetService

logger = logging.getLogger("expr_gen.download")
router = APIRouter()

@router.get("/download/{session_id}/metadata")
async def download_metadata(session_id: str):
    session = HistoryService.instance().get_session(session_id)
    if not session:
        # Check if session_id is actually a person_id
        person_dir = DATASET_DIR / session_id
        meta_path = person_dir / "metadata.json"
        if meta_path.exists():
            return FileResponse(meta_path, media_type="application/json", filename=f"{session_id}_metadata.json")
        raise HTTPException(status_code=404, detail="Session history or person dataset not found")
        
    person_id = session.person_id
    person_dir = DATASET_DIR / person_id
    meta_path = person_dir / "metadata.json"
    
    if not meta_path.exists():
        # Fallback: construct it from history
        return JSONResponse(content=session.dict())
        
    return FileResponse(meta_path, media_type="application/json", filename=f"{person_id}_metadata.json")

@router.get("/download/{session_id}/zip")
async def download_zip(session_id: str):
    session = HistoryService.instance().get_session(session_id)
    if not session:
        # Check if session_id is actually a person_id
        person_dir = DATASET_DIR / session_id
        if person_dir.exists() and person_dir.is_dir():
            person_id = session_id
        else:
            raise HTTPException(status_code=404, detail="Session history or person dataset not found")
    else:
        person_id = session.person_id
        person_dir = DATASET_DIR / person_id
    
    # Collect all images inside the person's dataset folder
    matched = []
    for path in person_dir.glob("*.jpg"):
        matched.append(path)
        
    meta_path = person_dir / "metadata.json"
    
    if not matched and not meta_path.exists():
        raise HTTPException(status_code=404, detail="No generated dataset files found for this session/subject")

    zip_path = DATASET_DIR / f"{session_id}_dataset.zip"
    
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        # Write images
        for path in matched:
            zf.write(path, arcname=f"{person_id}/{path.name}")
        # Write metadata.json
        if meta_path.exists():
            zf.write(meta_path, arcname=f"{person_id}/metadata.json")

    return FileResponse(zip_path, media_type="application/zip", filename=f"{person_id}_dataset.zip")

@router.get("/download/{session_id}/{expression}")
async def download_single(session_id: str, expression: str):
    if expression not in EXPRESSIONS:
        raise HTTPException(status_code=400, detail="Unknown expression")

    path = GENERATED_DIR / expression / f"{session_id}_{expression}.png"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Image not found")

    return FileResponse(path, media_type="image/png", filename=path.name)

@router.get("/dataset")
async def get_dataset():
    """Returns a list of all subjects (persons) generated in the dataset and their metadata."""
    if not DATASET_DIR.exists():
        return []
        
    subjects = []
    for person_dir in DATASET_DIR.iterdir():
        if person_dir.is_dir() and person_dir.name.startswith("person"):
            meta_path = person_dir / "metadata.json"
            meta_content = {}
            if meta_path.exists():
                try:
                    with open(meta_path, "r") as f:
                        meta_content = json.load(f)
                except Exception as e:
                    logger.error(f"Error reading metadata for {person_dir.name}: {e}")
                    
            images = [f.name for f in person_dir.glob("*.jpg")]
            subjects.append({
                "person_id": person_dir.name,
                "images": images,
                "metadata": meta_content
            })
            
    return sorted(subjects, key=lambda x: x["person_id"])
