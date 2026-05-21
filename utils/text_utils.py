from __future__ import annotations
"""文本工具 — 归一化、相似度、正则提取等。"""

import difflib
import re
from typing import Optional

_FULLWIDTH_MAP = str.maketrans(
    "　！＂＃＄％＆＇（）＊＋，－．／０１２３４５６７８９：；＜＝＞？＠"
    "ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ"
    "［＼］＾＿｀ａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ｛｜｝～",
    " !\"#$%&'()*+,-./"
    "0123456789:;<=>?@"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~",
)

_PUNCT_MAP = str.maketrans({
    "，": ",", "。": ".", "；": ";", "：": ":",
    "？": "?", "！": "!", "（": "(", "）": ")",
    "【": "[", "】": "]", "「": '"', "」": '"',
    "『": "'", "』": "'", "—": "-", "…": "...",
    "　": " ",
})


def normalize_text(text: str) -> str:
    text = text.translate(_FULLWIDTH_MAP)
    text = text.translate(_PUNCT_MAP)
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'([：:（(）)，,。.；;]) +', r'\1', text)
    return text


def is_page_number(text: str) -> bool:
    t = text.strip()
    if re.fullmatch(r'\d{1,4}', t):
        return True
    if re.fullmatch(r'第\s*\d+\s*页', t):
        return True
    if re.fullmatch(r'- \d+ -', t):
        return True
    return False


def is_noise_line(text: str) -> bool:
    t = text.strip()
    if not t:
        return True
    if is_page_number(t):
        return True
    noise_patterns = [r'HYPERLINK', r'TOC \\o', r'PAGEREF\s+_Toc',
                      r'^\s*\\[a-zA-Z]', r'\bFORMTEXT\b', r'^目\s*录$']
    return any(re.search(p, t) for p in noise_patterns)


_CLAUSE_NO_PATTERNS = [
    (r'^第([一二三四五六七八九十百]+)部分', 'part'),
    (r'^([一二三四五六七八九十百]+)[、．.]', 'chinese'),
    (r'^第([一二三四五六七八九十百\d]+)条', 'article'),
    (r'^(\d{1,3})[\.、](?!\d)', 'arabic'),
    (r'^(\d{1,3}\.\d{1,3}(?:\.\d{1,3})?)', 'decimal'),
    (r'^[（(](\d{1,3})[）)]', 'paren'),
    (r'^附件([一二三四五六七八九十\d]+)', 'appendix'),
    (r'^(专用合同条款|通用合同条款)', 'special'),
]


def detect_clause_no(text: str) -> Optional[str]:
    t = text.strip()
    for pattern, _ in _CLAUSE_NO_PATTERNS:
        m = re.match(pattern, t)
        if m:
            return m.group(0).rstrip('、．. ')
    return None


def similarity(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, normalize_text(a), normalize_text(b)).ratio()


def extract_amounts(text: str) -> list[str]:
    pattern = r'[\d,，]+(?:\.\d+)?\s*(?:元|万元|亿元|元整|元人民币)'
    return re.findall(pattern, text)


def extract_dates(text: str) -> list[str]:
    patterns = [
        r'\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日',
        r'\d{4}[-/]\d{1,2}[-/]\d{1,2}',
        r'\d{4}\s*年\s*\d{1,2}\s*月',
    ]
    results = []
    for p in patterns:
        results.extend(re.findall(p, text))
    return results


def extract_percentages(text: str) -> list[str]:
    return re.findall(r'\d+(?:\.\d+)?\s*%', text)


def extract_contract_numbers(text: str) -> list[str]:
    pattern = (
        r'(?:合同编号|合同号|协议编号|甲方合同编号|乙方合同编号)'
        r'[：:\s]*'
        r'([A-Za-z0-9][A-Za-z0-9._\-/]{3,50})'
    )
    return re.findall(pattern, text)


def is_weak_clause_no(clause_no: Optional[str]) -> bool:
    if not clause_no:
        return True
    return bool(re.match(r'^(?:\d{1,2}|[（(]\d{1,2}[）)])$', clause_no.strip()))


def is_child_clause_no(clause_no: Optional[str]) -> bool:
    if not clause_no:
        return False
    return bool(re.match(r'^\d+\.\d+(?:\.\d+)*$', clause_no.strip()))


def get_parent_clause_no(clause_no: str) -> Optional[str]:
    parts = clause_no.strip().split('.')
    if len(parts) < 2:
        return None
    return '.'.join(parts[:-1])


def normalize_amount(text: str) -> Optional[float]:
    t = re.sub(r'[,，\s]', '', text)
    m = re.search(r'([\d.]+)\s*(亿元|万元|元)', t)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2)
    if unit == '亿元':
        val *= 1e8
    elif unit == '万元':
        val *= 1e4
    return val
