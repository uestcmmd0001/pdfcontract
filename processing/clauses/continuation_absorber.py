from __future__ import annotations
"""无编号续段吸收 — 把跟在有编号条款后面的无编号续段合并进去。

场景：OCR 把一个条款切成了两段：
  right_scl_0085: 7.2 前半段，结尾"由此增加的费用和"
  right_scl_0086: 无编号，clause_path=["二","7","7.2"]，内容"（或）延误的工期..."

right_scl_0086 应被吸收到 right_scl_0085，使 7.2 包含完整内容。
"""

import logging
import re
from pathlib import Path
from typing import Optional

from pmod.models.schemas import ClauseBlock

logger = logging.getLogger("pdf_compare")

# 续段开头特征：以这些词开头的无编号块很可能是上一条款的续文
_CONTINUATION_START_RE = re.compile(
    r'^[（(]?(?:或|及|并|同时|由此|因此|另外|此外|但|但是|否则|如|若|当|在此|为此)'
    r'|^[（(][或及并]'
    r'|^[、，。；]'
)

# 上一条款结尾未完结特征：以这些字符结尾说明句子未结束
_UNFINISHED_END_RE = re.compile(
    r'[和及、，,]$'
    r'|[（(]$'
    r'|[：:]$'
)

# 不吸收的 block_role
_SKIP_ROLES = {"table", "signature", "appendix_toc"}


def _is_continuation_candidate(clause: ClauseBlock) -> bool:
    """判断一个条款块是否可能是续段。"""
    # 必须无编号
    if clause.clause_no:
        return False
    # 不吸收特殊类型
    role = getattr(clause, 'block_role', None) or "unknown"
    if role in _SKIP_ROLES:
        return False
    # 文本不能为空
    text = (clause.text or "").strip()
    if not text:
        return False
    return True


def _should_absorb(prev: ClauseBlock, curr: ClauseBlock) -> tuple[bool, str]:
    """
    判断 curr 是否应该被吸收到 prev。

    Returns:
        (should_absorb, reason)
    """
    if not _is_continuation_candidate(curr):
        return False, ""

    # prev 必须有编号（有编号的条款才能吸收续段）
    if not prev.clause_no:
        return False, ""

    # prev 不能是 table/signature
    prev_role = getattr(prev, 'block_role', None) or "unknown"
    if prev_role in _SKIP_ROLES:
        return False, ""

    # 页码约束：续段必须在同页或下一页
    if curr.page_start > prev.page_end + 1:
        return False, ""

    # clause_path 约束：续段的路径应该是 prev 路径的子集或相同
    prev_path = getattr(prev, 'clause_path', []) or []
    curr_path = getattr(curr, 'clause_path', []) or []

    # 续段路径应该包含 prev 的路径（或相同）
    path_ok = False
    if prev_path and curr_path:
        # curr_path 是 prev_path 的前缀或相同
        if curr_path == prev_path or curr_path == prev_path[:-1]:
            path_ok = True
        # curr_path 包含 prev 的 clause_no
        elif prev.clause_no and prev.clause_no in curr_path:
            path_ok = True
    elif not curr_path:
        # 续段没有路径信息，保守允许（同页）
        path_ok = curr.page_start == prev.page_start

    if not path_ok:
        return False, ""

    # 文本特征判断
    curr_text = (curr.text or "").strip()
    prev_text = (prev.text or "").strip()

    # 条件1：续段开头有续文特征词
    if _CONTINUATION_START_RE.match(curr_text):
        return True, "continuation_start_keyword"

    # 条件2：前一条款结尾未完结
    if prev_text and _UNFINISHED_END_RE.search(prev_text):
        return True, "prev_unfinished_ending"

    # 条件3：同页且路径完全相同，文本不像新标题（无条款编号开头）
    if curr.page_start == prev.page_start and curr_path == prev_path:
        # 确认不是新标题（新标题通常很短且以编号开头）
        if len(curr_text) > 10:
            return True, "same_page_same_path"

    return False, ""


def absorb_continuations(
    clauses: list[ClauseBlock],
) -> tuple[list[ClauseBlock], list[dict]]:
    """
    遍历条款列表，把无编号续段吸收到前一个有编号条款。

    Returns:
        (merged_clauses, absorbed_examples)
    """
    if not clauses:
        return clauses, []

    result: list[ClauseBlock] = []
    absorbed_examples: list[dict] = []

    for clause in clauses:
        if result and _is_continuation_candidate(clause):
            prev = result[-1]
            should, reason = _should_absorb(prev, clause)
            if should:
                # 吸收：合并文本和元数据
                absorbed_examples.append({
                    "absorbed_clause_id": clause.clause_id,
                    "target_clause_id": prev.clause_id,
                    "page": clause.page_start,
                    "target_clause_no": prev.clause_no,
                    "text_preview": (clause.text or "")[:80],
                    "reason": reason,
                })
                result[-1] = ClauseBlock(
                    clause_id=prev.clause_id,
                    source_file=prev.source_file,
                    clause_no=prev.clause_no,
                    title=prev.title,
                    text=prev.text + "\n" + clause.text,
                    source_blocks=prev.source_blocks + clause.source_blocks,
                    page_start=prev.page_start,
                    page_end=clause.page_end,
                    bbox_list=prev.bbox_list + clause.bbox_list,
                    anchor_type=prev.anchor_type,
                    confidence=min(prev.confidence or 0.8, clause.confidence or 0.8),
                    parent_no=prev.parent_no,
                    clause_path=prev.clause_path,
                    block_role=prev.block_role,
                )
                continue

        result.append(clause)

    if absorbed_examples:
        logger.info(
            f"续段吸收: {len(absorbed_examples)} 个无编号续段被合并 "
            f"(source_file={clauses[0].source_file if clauses else '?'})"
        )

    return result, absorbed_examples
