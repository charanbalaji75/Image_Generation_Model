import os
import logging
from PIL import Image
from transformers import pipeline

from utils.config import FER_MODEL_ID, DEVICE, FER_CONFIDENCE_THRESHOLD

logger = logging.getLogger("expr_gen.fer")

class FERValidator:
    _instance = None

    def __init__(self):
        self.classifier = None
        self._loaded = False

    @classmethod
    def instance(cls) -> "FERValidator":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def load(self):
        if self._loaded:
            return
        
        # Choose GPU/CPU device index for transformers pipeline
        device = 0 if DEVICE == "cuda" else -1
        logger.info(f"FER: Loading classification pipeline for '{FER_MODEL_ID}' on device: {device}")
        
        try:
            import os
            token = os.environ.get("HF_TOKEN", False)
            try:
                self.classifier = pipeline(
                    "image-classification",
                    model=FER_MODEL_ID,
                    device=device,
                    token=token
                )
            except Exception as e_token:
                logger.warning(f"Failed to load FER model online with default token ({e_token}). Retrying with token=False...")
                self.classifier = pipeline(
                    "image-classification",
                    model=FER_MODEL_ID,
                    device=device,
                    token=False
                )
            self._loaded = True
        except Exception as e:
            logger.warning(f"Failed to load FER model online ({e}). Retrying with local cached files only...")
            try:
                from transformers import AutoImageProcessor, AutoModelForImageClassification
                processor = AutoImageProcessor.from_pretrained(FER_MODEL_ID, local_files_only=True)
                model = AutoModelForImageClassification.from_pretrained(FER_MODEL_ID, local_files_only=True)
                self.classifier = pipeline(
                    "image-classification",
                    model=model,
                    image_processor=processor,
                    device=device
                )
                self._loaded = True
                logger.info("Successfully loaded FER model from local cache.")
            except Exception as e_local:
                logger.error(f"Failed to load FER validation model locally: {e_local}")
                raise RuntimeError(f"Could not load FER model: {e_local}") from e

    def validate(self, pil_image: Image.Image, target_expression: str) -> tuple[bool, float]:
        """
        Classifies the image and verifies if the target expression is detected
        with >= 90% confidence.
        
        Returns:
            (passed: bool, confidence: float)
        """
        self.load()
        
        try:
            results = self.classifier(pil_image)
        except Exception as e:
            logger.error(f"Error during FER model classification: {e}")
            return False, 0.0
            
        # Example output structure: [{'label': 'happy', 'score': 0.98}, {'label': 'neutral', 'score': 0.01}, ...]
        target = target_expression.lower().strip()
        confidence = 0.0
        top_label = results[0]['label'].lower().strip() if results else None
        top_score = results[0]['score'] if results else 0.0
        
        # Soft matching: check if target is a substring or close match of the classification labels
        for res in results:
            label = res['label'].lower().strip()
            # Match happy/happy, surprise/surprised, disgust/disgusted, etc.
            if label == target or label.startswith(target[:4]) or target.startswith(label[:4]):
                confidence = float(res['score'])
                break
                
        # Auto-regeneration flag is based on whether the target expression is matched with >= configurable threshold
        passed = (confidence >= FER_CONFIDENCE_THRESHOLD)
        
        logger.info(
            f"FER Validation for '{target_expression}': target_confidence={confidence:.3f}, "
            f"top_prediction='{top_label}' ({top_score:.3f}), passed={passed}"
        )
        
        return passed, confidence
