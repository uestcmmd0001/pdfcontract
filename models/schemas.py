from __future__ import annotations
"""PDF 对比系统数据模型。"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DocumentBlock:
    """PDF 页面中的最小结构化文本块。"""
    block_id: str
    source_file: str           # "left" | "right"
    source_type: str           # pdf_text / pdf_ocr / image
    page: int
    type: str                  # paragraph / title / table / image / footer
    text: str
    raw_text: str
    bbox: Optional[list] = None
    bbox_source: Optional[str] = None   # pymupdf / ocr / vlm / estimated
    confidence: Optional[float] = None  # 提取置信度 0~1
    text_quality: Optional[str] = None  # good / weak / garbled / empty


@dataclass
class ClauseBlock:
    """合同条款块，由多个 DocumentBlock 合并而成。"""
    clause_id: str
    source_file: str           # "left" | "right"
    clause_no: Optional[str]
    title: Optional[str]
    text: str
    source_blocks: list[str]   # block_id 列表
    page_start: int
    page_end: int
    bbox_list: list            # 所有 source_blocks 的 bbox 列表
    anchor_type: Optional[str] = None   # strong / weak / none
    confidence: Optional[float] = None  # extraction_confidence 均值
    # 层级信息（P1A-2 新增）
    parent_no: Optional[str] = None          # 直接父条款编号，如 11.1 的 parent_no=11
    clause_path: list[str] = field(default_factory=list)  # 完整路径，如 ["第二部分","三","11","11.1"]
    block_role: Optional[str] = None         # body_clause / appendix_toc / appendix_body / table / signature / unknown


@dataclass
class MatchedPair:
    """左右两侧条款块的匹配关系。"""
    pair_id: str
    left_clause_id: Optional[str]
    right_clause_id: Optional[str]
    match_type: str            # clause_no / title / text / missing_in_right / extra_in_right / low_confidence
    match_score: float
    match_confidence: float
    need_human_review: bool = False
    left_extra_clause_ids: Optional[list[str]] = None
    right_extra_clause_ids: Optional[list[str]] = None


@dataclass
class EvidenceItem:
    """字段证据条目，由 evidence_builder 生成，供 LLM 参考。"""
    field: str                 # 字段名，如 amount / date / contract_no
    left_value: Optional[str]
    right_value: Optional[str]
    context: Optional[str]     # 字段出现的上下文描述
    confidence: float          # 提取置信度
    reason: Optional[str] = None  # 低置信时的原因说明


@dataclass
class LLMJudgeResult:
    """LLM 语义判断结果。"""
    pair_id: str
    is_different: bool
    diff_type: str             # 无差异 / 非实质差异 / 实质变化 / 疑似OCR错误 / 缺失 / 新增
    severity: str              # none / low / medium / high
    summary: str
    details: list[dict] = field(default_factory=list)
    diff_confidence: float = 0.8
    need_human_review: bool = False
    raw_response: Optional[str] = None


@dataclass
class DiffResult:
    """最终差异结果，包含三类置信度。"""
    diff_id: str
    pair_id: str
    diff_type: str
    severity: str
    summary: str
    details: list[dict]
    left_text: str
    right_text: str
    left_pages: list[int]
    right_pages: list[int]
    extraction_confidence: float        # 内容提取可信度
    match_confidence: Optional[float]   # 块匹配可信度，新增/缺失类为 None
    diff_confidence: float              # 差异判断可信度
    presence_confidence: Optional[float]  # 新增/缺失类专用：系统对"确实存在/缺失"的判断可信度
    confidence_level: str               # high / medium / low（取参与计算的置信度最小值）
    need_human_review: bool
    review_reasons: list[str] = field(default_factory=list)
    result_layer: str = "review_item"    # confirmed_diff / review_item / merged_item / parsing_issue


@dataclass
class SuppressedDiff:
    """被系统规则抑制的候选差异，用于开发诊断和审计追踪。"""
    suppressed_id: str
    pair_id: str
    left_clause_id: Optional[str]
    right_clause_id: Optional[str]
    suppressed_by: str
    reason: str
    source_layer: str
    diff_type: str
    severity: str
    left_pages: list[int]
    right_pages: list[int]
    left_text: str
    right_text: str
    match_confidence: Optional[float]
    diff_confidence: Optional[float]
    evidence: list[dict] = field(default_factory=list)
    details: dict = field(default_factory=dict)
