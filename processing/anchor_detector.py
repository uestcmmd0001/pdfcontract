from __future__ import annotations
"""锚点识别 — 识别强锚点和弱锚点。"""

import re
from pmod.models.schemas import DocumentBlock
from pmod.utils.text_utils import detect_clause_no

# 强锚点：条款编号类，正则可靠识别
_STRONG_ANCHOR_PATTERNS = [
    r'^第[一二三四五六七八九十百]+部分',
    r'^第[一二三四五六七八九十百\d]+条',
    r'^[一二三四五六七八九十百]+[、．.]',
    r'^\d{1,3}\.\d{1,3}(?:\.\d{1,3})?',
    r'^附件[一二三四五六七八九十\d]+',
    r'^(专用合同条款|通用合同条款)',
]

# 弱锚点：业务关键词
_WEAK_ANCHOR_KEYWORDS = [
    '合同价款', '付款方式', '付款条件', '保修范围', '保修期',
    '工程量清单', '违约责任', '争议解决', '合同变更', '合同终止',
    '质量标准', '验收标准', '交货地点', '交货日期', '安装调试',
]


def detect_anchor_type(text: str) -> str:
    """
    判断文本的锚点类型。

    Returns:
        "strong" | "weak" | "none"
    """
    t = text.strip()
    for pattern in _STRONG_ANCHOR_PATTERNS:
        if re.match(pattern, t):
            return "strong"
    for kw in _WEAK_ANCHOR_KEYWORDS:
        if kw in t and len(t) < 60:
            return "weak"
    return "none"


def annotate_anchor_types(blocks: list[DocumentBlock]) -> list[DocumentBlock]:
    """为 DocumentBlock 列表标注锚点类型（存入 type 字段辅助信息）。"""
    for block in blocks:
        anchor = detect_anchor_type(block.text)
        if anchor != "none" and block.type == "paragraph":
            block.type = "title"
    return blocks
