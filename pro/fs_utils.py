from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def copy_into(src: str, dst_dir: Path, dst_name: Optional[str] = None) -> str:
    src_p = Path(src)
    ensure_dir(dst_dir)
    name = dst_name or src_p.name
    dst = dst_dir / name
    shutil.copy2(src_p, dst)
    return str(dst)

