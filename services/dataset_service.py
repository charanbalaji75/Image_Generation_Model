import json
import logging
import shutil
import time
from pathlib import Path
from typing import Dict, Any

from utils.config import DATASET_DIR

logger = logging.getLogger("expr_gen.dataset")

class DatasetService:
    _instance = None

    def __init__(self):
        self.dataset_dir: Path = DATASET_DIR
        self.dataset_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def instance(cls) -> "DatasetService":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def get_next_person_id(self) -> str:
        """Finds the next available folder name like person001, person002, etc."""
        existing = [d for d in self.dataset_dir.iterdir() if d.is_dir() and d.name.startswith("person")]
        if not existing:
            return "person001"
            
        indices = []
        for folder in existing:
            try:
                # Parse numeric index from e.g. "person012" => 12
                idx_str = folder.name.replace("person", "")
                indices.append(int(idx_str))
            except ValueError:
                continue
                
        if not indices:
            return "person001"
            
        next_idx = max(indices) + 1
        return f"person{next_idx:03d}"

    def write_dataset_metadata(self, person_id: str, metadata: Dict[str, Any]):
        """Saves metadata.json inside the person folder."""
        person_dir = self.dataset_dir / person_id
        person_dir.mkdir(parents=True, exist_ok=True)
        
        meta_file = person_dir / "metadata.json"
        
        # Load existing if available to append/merge, or create new
        existing_meta = {}
        if meta_file.exists():
            try:
                with open(meta_file, "r") as f:
                    existing_meta = json.load(f)
            except Exception as e:
                logger.error(f"Error reading existing metadata: {e}")
                
        # Merge metadata
        existing_meta.update(metadata)
        
        try:
            with open(meta_file, "w") as f:
                json.dump(existing_meta, f, indent=2)
        except Exception as e:
            logger.error(f"Error writing metadata.json: {e}")

    def export_to_dataset(
        self,
        person_id: str,
        expression: str,
        image_path: str,
        confidence: float,
        seed: int,
        prompt: str,
        metrics: dict
    ) -> str:
        """
        Copies a generated expression image to the dataset/personXXX/expression.jpg path
        and updates the corresponding metadata.json.
        """
        person_dir = self.dataset_dir / person_id
        person_dir.mkdir(parents=True, exist_ok=True)
        
        # Save as expression.jpg
        dest_path = person_dir / f"{expression}.jpg"
        
        try:
            shutil.copy2(image_path, dest_path)
        except Exception as e:
            logger.error(f"Failed to copy image to dataset directory: {e}")
            raise IOError(f"Could not export image to dataset: {e}")
            
        # Update metadata.json
        img_metadata = {
            "timestamp": time.time(),
            "expression": expression,
            "confidence": confidence,
            "seed": seed,
            "prompt": prompt,
            "metrics": metrics
        }
        
        # Structure the metadata.json as key-value per expression
        self.write_dataset_metadata(person_id, {expression: img_metadata})
        
        return str(dest_path)
