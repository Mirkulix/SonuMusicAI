import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


def _safe_slug(s: str, max_len: int = 60) -> str:
    s = s.strip().lower()
    s = re.sub(r"[^a-z0-9äöüß\-_\s]+", "", s)
    s = re.sub(r"\s+", "-", s)
    return s[:max_len].strip("-") or "project"


def _ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


@dataclass
class Project:
    project_id: str
    root: Path

    @property
    def meta_path(self) -> Path:
        return self.root / "project.json"

    def save_meta(self, data: Dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.meta_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def load_meta(self) -> Dict[str, Any]:
        if not self.meta_path.exists():
            return {}
        return json.loads(self.meta_path.read_text(encoding="utf-8"))


def create_project(base_dir: Path, name: str) -> Project:
    pid = f"{_ts()}_{_safe_slug(name)}"
    root = base_dir / "projects" / pid
    pr = Project(project_id=pid, root=root)
    pr.save_meta({"project_id": pid, "name": name, "created_at": datetime.now().isoformat()})
    return pr


def get_project(base_dir: Path, project_id: str) -> Project:
    project_id = project_id.strip()
    root = base_dir / "projects" / project_id
    return Project(project_id=project_id, root=root)
