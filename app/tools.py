"""Actions that change something: saving and listing study plans."""
import json
import os
import threading
from pathlib import Path

from app.schemas import StudyPlan

MAX_PLANS = 50


class PlanStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def list(self, user: str = "local") -> list[StudyPlan]:
        if not self.path.exists():
            return []
        return [StudyPlan.model_validate(p) for p in json.loads(self.path.read_text("utf-8"))]

    def save(self, plan: StudyPlan, user: str = "local") -> None:
        # The file path is fixed: the model can never choose where to write.
        with self._lock:
            plans = (self.list() + [plan])[-MAX_PLANS:]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(json.dumps([p.model_dump() for p in plans]), "utf-8")
            os.replace(temporary, self.path)
