from __future__ import annotations
"""JSON 导出 — 保存中间结果和最终结果。"""

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

logger = logging.getLogger("pdf_compare")


def _to_dict(obj: Any) -> Any:
    if hasattr(obj, '__dataclass_fields__'):
        return asdict(obj)
    return obj


def save_intermediate(run_dir: str | Path, filename: str, data: Any) -> Path:
    path = Path(run_dir) / "intermediate" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, list):
        serialized = [_to_dict(d) for d in data]
    else:
        serialized = _to_dict(data)
    path.write_text(json.dumps(serialized, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.debug(f"中间结果已保存: {path}")
    return path


def save_output(run_dir: str | Path, filename: str, data: Any) -> Path:
    path = Path(run_dir) / "output" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, list):
        serialized = [_to_dict(d) for d in data]
    else:
        serialized = _to_dict(data)
    path.write_text(json.dumps(serialized, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"输出已保存: {path}")
    return path
