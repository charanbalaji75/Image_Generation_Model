import os
import json
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from PIL import Image

from utils.config import DATASET_DIR, UPLOAD_DIR, EXPRESSIONS
from models.face_detector import FaceDetector

class ExpressionDataset(Dataset):
    def __init__(self, dataset_dir=None, transform=None, size=256, num_synthetic_samples=100):
        super().__init__()
        self.dataset_dir = Path(dataset_dir or DATASET_DIR)
        self.transform = transform
        self.size = size
        self.pairs = []
        
        # Try to initialize FaceDetector for on-the-fly embeddings
        try:
            self.detector = FaceDetector()
        except Exception as e:
            print(f"Warning: could not initialize FaceDetector in Dataset: {e}. Using dummy embeddings.")
            self.detector = None

        self._build_pairs()
        
        # Fallback to synthetic data if no real pairs exist
        if len(self.pairs) == 0:
            print(f"No real dataset pairs found in {self.dataset_dir}. Generating {num_synthetic_samples} synthetic training pairs.")
            self.is_synthetic = True
            self.num_samples = num_synthetic_samples
        else:
            print(f"Loaded {len(self.pairs)} real face-expression pairs for training.")
            self.is_synthetic = False
            self.num_samples = len(self.pairs)

    def _build_pairs(self):
        """Scans dataset/person* folders for expression pairings"""
        if not self.dataset_dir.exists():
            return
            
        # Parse history to map session_ids / person_ids to original uploaded/aligned faces
        history_file = self.dataset_dir / "history.json"
        history_map = {}
        if history_file.exists():
            try:
                with open(history_file, "r") as f:
                    history = json.load(f)
                for entry in history:
                    p_id = entry.get("person_id")
                    s_id = entry.get("session_id")
                    if p_id and s_id:
                        history_map[p_id] = s_id
            except Exception as e:
                print(f"Error loading history in dataset: {e}")

        # Scan person folders
        for folder in self.dataset_dir.iterdir():
            if folder.is_dir() and folder.name.startswith("person"):
                person_id = folder.name
                
                # Determine source face:
                # 1. Prefer aligned original face in uploads/
                source_path = None
                s_id = history_map.get(person_id)
                if s_id:
                    aligned_path = UPLOAD_DIR / f"{s_id}_aligned.png"
                    if aligned_path.exists():
                        source_path = aligned_path
                
                # 2. Fallback to neutral.jpg if original not found
                if not source_path or not source_path.exists():
                    neutral_path = folder / "neutral.jpg"
                    if neutral_path.exists():
                        source_path = neutral_path
                        
                # 3. Fallback to any file if neutral.jpg not found
                if not source_path or not source_path.exists():
                    jpgs = list(folder.glob("*.jpg"))
                    if jpgs:
                        source_path = jpgs[0]
                        
                if not source_path or not source_path.exists():
                    continue

                # Add pairs for all target expressions in this folder
                for img_path in folder.glob("*.jpg"):
                    expr_name = img_path.stem.lower().strip()
                    if expr_name in EXPRESSIONS:
                        self.pairs.append({
                            "source_path": str(source_path),
                            "target_path": str(img_path),
                            "expression": expr_name
                        })

    def __len__(self):
        return self.num_samples

    def _generate_synthetic_sample(self, idx):
        """Generates a synthetic face-like pair dynamically for dry-run training"""
        # Choose a target expression index
        expr_idx = idx % len(EXPRESSIONS)
        expr_name = EXPRESSIONS[expr_idx]
        
        # Create a synthetic "identity" represented by base colors and shapes
        identity_seed = idx // len(EXPRESSIONS)
        np.random.seed(identity_seed)
        
        # Random face/hair color
        base_color = np.random.randint(100, 200, size=3, dtype=np.uint8)
        hair_color = np.random.randint(20, 80, size=3, dtype=np.uint8)
        
        # Generate Source Face Image
        src_img = np.zeros((self.size, self.size, 3), dtype=np.uint8)
        # Background
        src_img[:, :] = [240, 240, 240]
        # Hair
        cv2.circle(src_img, (self.size//2, self.size//2 - 20), 90, hair_color.tolist(), -1)
        # Face circle
        cv2.circle(src_img, (self.size//2, self.size//2 + 10), 75, base_color.tolist(), -1)
        # Eyes (neutral position)
        cv2.circle(src_img, (self.size//2 - 25, self.size//2 - 10), 10, (255, 255, 255), -1)
        cv2.circle(src_img, (self.size//2 - 25, self.size//2 - 10), 4, (0, 0, 0), -1)
        cv2.circle(src_img, (self.size//2 + 25, self.size//2 - 10), 10, (255, 255, 255), -1)
        cv2.circle(src_img, (self.size//2 + 25, self.size//2 - 10), 4, (0, 0, 0), -1)
        # Mouth (neutral)
        cv2.line(src_img, (self.size//2 - 20, self.size//2 + 35), (self.size//2 + 20, self.size//2 + 35), (0, 0, 0), 3)

        # Generate Target Face Image (adjusting eyebrows/mouth based on expression)
        tgt_img = src_img.copy()
        
        # Redraw mouth/eyebrows according to expression
        if expr_name == "happy":
            # Draw smile
            cv2.ellipse(tgt_img, (self.size//2, self.size//2 + 30), (20, 15), 0, 0, 180, (0, 0, 255), 3)
        elif expr_name == "sad":
            # Draw frown
            cv2.ellipse(tgt_img, (self.size//2, self.size//2 + 45), (20, 15), 0, 180, 360, (255, 0, 0), 3)
        elif expr_name == "angry":
            # Angled eyebrows
            cv2.line(tgt_img, (self.size//2 - 35, self.size//2 - 25), (self.size//2 - 15, self.size//2 - 18), (0, 0, 0), 3)
            cv2.line(tgt_img, (self.size//2 + 15, self.size//2 - 18), (self.size//2 + 35, self.size//2 - 25), (0, 0, 0), 3)
            # Angry mouth
            cv2.line(tgt_img, (self.size//2 - 15, self.size//2 + 35), (self.size//2 + 15, self.size//2 + 35), (0, 0, 0), 4)
        elif expr_name == "surprise":
            # Open mouth
            cv2.circle(tgt_img, (self.size//2, self.size//2 + 35), 15, (0, 0, 0), -1)
            # Raised eyebrows
            cv2.ellipse(tgt_img, (self.size//2 - 25, self.size//2 - 22), (12, 6), 0, 180, 360, (0, 0, 0), 2)
            cv2.ellipse(tgt_img, (self.size//2 + 25, self.size//2 - 22), (12, 6), 0, 180, 360, (0, 0, 0), 2)
        elif expr_name == "fear":
            # Wide eyes (larger white area)
            cv2.circle(tgt_img, (self.size//2 - 25, self.size//2 - 10), 14, (255, 255, 255), -1)
            cv2.circle(tgt_img, (self.size//2 - 25, self.size//2 - 10), 3, (0, 0, 0), -1)
            cv2.circle(tgt_img, (self.size//2 + 25, self.size//2 - 10), 14, (255, 255, 255), -1)
            cv2.circle(tgt_img, (self.size//2 + 25, self.size//2 - 10), 3, (0, 0, 0), -1)
            # Small wavy mouth
            cv2.ellipse(tgt_img, (self.size//2, self.size//2 + 35), (10, 5), 0, 0, 360, (0, 0, 0), 2)
        elif expr_name == "disgust":
            # Wrinkled mouth nose
            cv2.line(tgt_img, (self.size//2 - 15, self.size//2 + 30), (self.size//2 + 15, self.size//2 + 38), (0, 0, 0), 3)

        # Convert to float tensors in [0, 1]
        src_t = torch.from_numpy(src_img).permute(2, 0, 1).float() / 255.0
        tgt_t = torch.from_numpy(tgt_img).permute(2, 0, 1).float() / 255.0
        
        # Create a dummy embedding of size 512
        # Use target seed to ensure consistent identity embedding
        np.random.seed(identity_seed)
        dummy_emb = np.random.randn(512).astype(np.float32)
        dummy_emb = dummy_emb / np.linalg.norm(dummy_emb)
        emb_t = torch.from_numpy(dummy_emb)
        
        return {
            "source": src_t,
            "target": tgt_t,
            "expression": expr_name,
            "face_embedding": emb_t
        }

    def __getitem__(self, idx):
        if self.is_synthetic:
            return self._generate_synthetic_sample(idx)

        pair = self.pairs[idx]
        expr_name = pair["expression"]
        
        try:
            # Read images
            src_bgr = cv2.imread(pair["source_path"])
            tgt_bgr = cv2.imread(pair["target_path"])
            
            # Crop/Resize to size x size
            src_bgr = cv2.resize(src_bgr, (self.size, self.size))
            tgt_bgr = cv2.resize(tgt_bgr, (self.size, self.size))
            
            # BGR -> RGB
            src_rgb = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2RGB)
            tgt_rgb = cv2.cvtColor(tgt_bgr, cv2.COLOR_BGR2RGB)
            
            src_t = torch.from_numpy(src_rgb).permute(2, 0, 1).float() / 255.0
            tgt_t = torch.from_numpy(tgt_rgb).permute(2, 0, 1).float() / 255.0
            
            # Detect embedding from source
            emb = None
            if self.detector is not None:
                faces = self.detector.detect(src_bgr)
                if faces:
                    emb = faces[0].normed_embedding.astype(np.float32)
                    
            if emb is None:
                emb = np.zeros(512, dtype=np.float32)
                emb[0] = 1.0 # default dummy unit vector
                
            emb_t = torch.from_numpy(emb)
            
            return {
                "source": src_t,
                "target": tgt_t,
                "expression": expr_name,
                "face_embedding": emb_t
            }
            
        except Exception as e:
            # Fallback to synthetic if reading file fails
            print(f"Error loading training sample {idx}: {e}. Falling back to synthetic.")
            return self._generate_synthetic_sample(idx)
