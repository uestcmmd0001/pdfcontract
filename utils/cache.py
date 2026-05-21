from __future__ import annotations
"""本地 JSON 文件缓存。"""

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("pdf_compare")


class FileCache:
    def __init__(self, cache_dir: str | Path):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _key_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, key: str) -> Optional[Any]:
        path = self._key_path(key)
        if not path.exists():
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"缓存读取失败 key={key}: {e}")
            return None

    def set(self, key: str, value: Any) -> None:
        path = self._key_path(key)
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(value, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning(f"缓存写入失败 key={key}: {e}")

    @staticmethod
    def make_key(*parts: str) -> str:
        combined = "||".join(str(p) for p in parts)
        return hashlib.sha256(combined.encode("utf-8")).hexdigest()
