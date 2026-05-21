from __future__ import annotations
"""Qwen API 客户端。"""

import base64
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Optional

import requests

logger = logging.getLogger("pdf_compare")


class QwenClient:
    def __init__(
        self,
        endpoint: str,
        model: str,
        api_key: Optional[str] = None,
        api_key_env: Optional[str] = None,
        timeout: int = 120,
        max_retries: int = 3,
    ):
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.api_key = api_key
        if not self.api_key and api_key_env:
            self.api_key = os.environ.get(api_key_env, "")

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _post(self, payload: dict) -> str:
        url = self.endpoint
        if not url.endswith("/chat/completions"):
            url = url + "/chat/completions"
        last_err = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = requests.post(url, headers=self._headers(), json=payload, timeout=self.timeout)
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"]
            except Exception as e:
                last_err = e
                logger.warning(f"API 请求失败 (attempt {attempt}/{self.max_retries}): {e}")
                if attempt < self.max_retries:
                    time.sleep(2 ** attempt)
        raise RuntimeError(f"API 请求失败，已重试 {self.max_retries} 次: {last_err}")

    def chat_text(self, messages: list[dict], temperature: float = 0) -> str:
        payload: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": temperature}
        return self._post(payload)

    def chat_image(
        self,
        prompt: str,
        image_path: str | Path,
        system_prompt: Optional[str] = None,
        temperature: float = 0,
    ) -> str:
        """图像+文本对话，用于 OCR。"""
        with open(image_path, "rb") as f:
            image_b64 = base64.b64encode(f.read()).decode("utf-8")
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
                {"type": "text", "text": prompt},
            ],
        })
        payload: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": temperature}
        return self._post(payload)


def extract_json_from_text(text: str) -> Optional[dict | list]:
    text = text.strip()
    m = re.search(r'```(?:json)?\s*([\s\S]+?)\s*```', text)
    if m:
        text = m.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for start_char, end_char in [('{', '}'), ('[', ']')]:
        start = text.find(start_char)
        if start == -1:
            continue
        end = text.rfind(end_char)
        if end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass
    return None
