import os
import torch
from fastapi import APIRouter
from pathlib import Path

from services.history_service import HistoryService
from utils.config import DATASET_DIR

router = APIRouter()

def get_dir_size(path: Path) -> int:
    """Computes total folder size in bytes recursively."""
    if not path.exists():
        return 0
    return sum(f.stat().st_size for f in path.glob('**/*') if f.is_file())

@router.get("/stats")
async def get_stats():
    history_svc = HistoryService.instance()
    sessions = history_svc.get_all_sessions()
    
    total_generated = 0
    total_time = 0.0
    time_count = 0
    
    fer_sum = 0.0
    fer_count = 0
    
    id_sim_sum = 0.0
    id_sim_count = 0
    
    # Calculate aggregate averages from history logs
    for s in sessions:
        for expr_name, detail in s.expressions.items():
            total_generated += 1
            # Retrieve metrics
            gen_time = detail.metrics.get("generation_time_s", 0.0)
            if gen_time > 0:
                total_time += gen_time
                time_count += 1
                
            fer_sum += detail.confidence
            fer_count += 1
            
            id_sim = detail.metrics.get("identity_similarity", 0.0)
            if id_sim > 0:
                id_sim_sum += id_sim
                id_sim_count += 1

    avg_time = total_time / time_count if time_count > 0 else 0.0
    avg_fer = fer_sum / fer_count if fer_count > 0 else 0.0
    avg_id_sim = id_sim_sum / id_sim_count if id_sim_count > 0 else 0.0

    # Retrieve GPU performance load stats
    gpu_allocated_mb = 0.0
    gpu_max_allocated_mb = 0.0
    gpu_name = "N/A"
    
    if torch.cuda.is_available():
        gpu_allocated_mb = torch.cuda.memory_allocated() / (1024 * 1024)
        gpu_max_allocated_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        gpu_name = torch.cuda.get_device_name(0)

    # Process RAM load (using psutil with graceful fallback)
    ram_usage_mb = 0.0
    try:
        import psutil
        process = psutil.Process(os.getpid())
        ram_usage_mb = process.memory_info().rss / (1024 * 1024)
    except Exception:
        # Fallback if psutil is not available
        pass

    # Dataset directory details
    dataset_bytes = get_dir_size(DATASET_DIR)
    dataset_size_mb = dataset_bytes / (1024 * 1024)
    
    subject_count = 0
    if DATASET_DIR.exists():
        subject_count = len([d for d in DATASET_DIR.iterdir() if d.is_dir() and d.name.startswith("person")])

    return {
        "images_generated": total_generated,
        "subjects_count": subject_count,
        "dataset_size_mb": round(dataset_size_mb, 2),
        "average_generation_time_s": round(avg_time, 2),
        "average_fer_accuracy": round(avg_fer, 4),
        "average_identity_similarity": round(avg_id_sim, 4),
        "system": {
            "device": "CUDA" if torch.cuda.is_available() else "CPU",
            "gpu_name": gpu_name,
            "gpu_allocated_mb": round(gpu_allocated_mb, 2),
            "gpu_max_allocated_mb": round(gpu_max_allocated_mb, 2),
            "process_ram_usage_mb": round(ram_usage_mb, 2)
        }
    }
