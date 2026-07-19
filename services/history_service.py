import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Any
from pydantic import BaseModel

from utils.config import HISTORY_FILE

logger = logging.getLogger("expr_gen.history")

class ExpressionDetail(BaseModel):
    image_path: str
    confidence: float
    seed: int
    timestamp: float
    metrics: Dict[str, float]
    prompt: str

class SessionHistory(BaseModel):
    session_id: str
    person_id: str
    timestamp: float
    original_image: str
    quality: Dict[str, Any]
    expressions: Dict[str, ExpressionDetail] = {}

class HistoryService:
    _instance = None

    def __init__(self):
        self.history_file: Path = HISTORY_FILE
        self._cache: List[SessionHistory] = []
        self._load_from_disk()

    @classmethod
    def instance(cls) -> "HistoryService":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _load_from_disk(self):
        if not self.history_file.exists():
            self._cache = []
            return
            
        try:
            with open(self.history_file, "r") as f:
                data = json.load(f)
                self._cache = [SessionHistory(**item) for item in data]
        except Exception as e:
            logger.error(f"Error loading history file: {e}")
            self._cache = []

    def _save_to_disk(self):
        try:
            self.history_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.history_file, "w") as f:
                json.dump([item.dict() for item in self._cache], f, indent=2)
        except Exception as e:
            logger.error(f"Error saving history file to disk: {e}")

    def add_session(
        self,
        session_id: str,
        person_id: str,
        original_image_path: str,
        quality_data: dict
    ) -> SessionHistory:
        # Check if session already exists, if so return it
        for session in self._cache:
            if session.session_id == session_id:
                return session

        session = SessionHistory(
            session_id=session_id,
            person_id=person_id,
            timestamp=time.time(),
            original_image=original_image_path,
            quality=quality_data,
            expressions={}
        )
        self._cache.append(session)
        self._save_to_disk()
        return session

    def add_expression(
        self,
        session_id: str,
        expression: str,
        image_path: str,
        confidence: float,
        seed: int,
        prompt: str,
        metrics: dict
    ) -> bool:
        for session in self._cache:
            if session.session_id == session_id:
                session.expressions[expression] = ExpressionDetail(
                    image_path=image_path,
                    confidence=confidence,
                    seed=seed,
                    timestamp=time.time(),
                    metrics=metrics,
                    prompt=prompt
                )
                self._save_to_disk()
                return True
        return False

    def get_all_sessions(self) -> List[SessionHistory]:
        self._load_from_disk()
        # Return newest first
        return sorted(self._cache, key=lambda s: s.timestamp, reverse=True)

    def get_session(self, session_id: str) -> Optional[SessionHistory]:
        self._load_from_disk()
        for session in self._cache:
            if session.session_id == session_id:
                return session
        return None

    def delete_session(self, session_id: str) -> bool:
        initial_len = len(self._cache)
        self._cache = [s for s in self._cache if s.session_id != session_id]
        if len(self._cache) < initial_len:
            self._save_to_disk()
            return True
        return False
