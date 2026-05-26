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
    """展示用轻度归一化：全角→半角、标点统一、空白压缩。保持可读性。"""
    text = text.translate(_FULLWIDTH_MAP)
    text = text.translate(_PUNCT_MAP)
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'([：:（(）)，,。.；;]) +', r'\1', text)
    return text


# ── 比较专用强归一化 ──────────────────────────────────────────────────────────

# 保护模式：匹配不应被处理的数字模式（金额小数、百分比、日期）
# 例如 186879.00、3.5%、2025.12.29、11.1、19.3
_PROTECT_PATTERNS = [
    r'\d+\.\d+%',          # 百分比：3.5%
    r'\d{4}\.\d{1,2}\.\d{1,2}',  # 日期：2025.12.29
    r'\d+\.\d+',           # 小数/子条款编号：186879.00 / 11.1
]


def _protect_numbers(text: str) -> tuple[str, dict]:
    """
    把需要保护的数字模式替换为占位符，返回 (处理后文本, 占位符映射)。
    处理完成后用 _restore_numbers 还原。
    """
    placeholders = {}
    counter = [0]

    def _replace(m):
        key = f"\x00NUM{counter[0]}\x00"
        placeholders[key] = m.group(0)
        counter[0] += 1
        return key

    # 按优先级从长到短匹配，避免短模式先匹配破坏长模式
    combined = '|'.join(f'(?:{p})' for p in _PROTECT_PATTERNS)
    result = re.sub(combined, _replace, text)
    return result, placeholders


def _restore_numbers(text: str, placeholders: dict) -> str:
    for key, val in placeholders.items():
        text = text.replace(key, val)
    return text


def normalize_for_compare(text: str) -> str:
    """
    比较专用强归一化。在 normalize_text 基础上额外处理：
    1. 保护金额/百分比/日期/子条款编号不被破坏
    2. 编号后空格统一：'29.工程' 和 '29. 工程' 归一为 '29.工程'
    3. 括号编号统一：'（1）' 和 '(1)' 归一为 '(1)'
    4. 中文字符间多余空格压缩（OCR 常见噪音）
    5. 换行统一为空格
    """
    # 先做轻度归一化
    text = normalize_text(text)

    # 保护数字模式
    text, placeholders = _protect_numbers(text)

    # 编号后空格统一：'29. 工程' -> '29.工程'，'11. 1' 不处理（已被保护）
    # 匹配：数字+点+空格+非数字 -> 数字+点+非数字
    text = re.sub(r'(\d+)\.\s+([^\d\x00])', r'\1.\2', text)

    # 括号编号统一：'(1)' 已经由 _PUNCT_MAP 处理了全角，这里确保空格
    # '(1) 承包人' -> '(1)承包人'（括号编号后空格去掉）
    text = re.sub(r'(\(\d+\))\s+', r'\1', text)

    # 中文字符之间的多余空格（OCR 常见：'工 程 设 计' -> '工程设计'）
    # 只压缩中文字符之间的空格，不影响中英文之间
    text = re.sub(r'([一-鿿])\s+([一-鿿])', r'\1\2', text)
    # 多次执行以处理连续多个空格
    text = re.sub(r'([一-鿿])\s+([一-鿿])', r'\1\2', text)

    # 数字和中文之间的多余空格（OCR 常见：'2025 年 12 月' -> '2025年12月'）
    text = re.sub(r'(\d)\s+([年月日])', r'\1\2', text)
    text = re.sub(r'([年月日])\s+(\d)', r'\1\2', text)

    # 还原保护的数字
    text = _restore_numbers(text, placeholders)

    # 最终压缩多余空格
    text = re.sub(r'\s+', ' ', text).strip()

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
    """基于 difflib 的文本相似度，0~1。比较前使用强归一化消除格式噪音。"""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(
        None,
        normalize_for_compare(a),
        normalize_for_compare(b),
    ).ratio()


# ── 层级推断工具函数（P1A-2）────────────────────────────────────────────────────

# 强锚点编号：在合同中具有全局唯一性，可作为路径节点
_STRONG_ANCHOR_RE = re.compile(
    r'^(?:'
    r'第[一二三四五六七八九十百]+部分'       # 第一部分
    r'|第[一二三四五六七八九十百\d]+条'       # 第一条
    r'|[一二三四五六七八九十百]+[、．.]'      # 一、二、
    r'|专用合同条款|通用合同条款'
    r'|附件[一二三四五六七八九十\d]+'         # 附件1、附件一
    r'|\d{1,3}\.\d{1,3}(?:\.\d{1,3})?'      # 11.1、19.3.1
    r')'
)

# 路径栈弱编号：这类编号不更新 context_stack。
# 注意：这是“层级构造”的规则，不等同于 matcher 里的“潜在局部重复编号”。
_WEAK_NO_RE = re.compile(r'^(?:\d{1}|[（(]\d{1,2}[）)])$')

# 潜在局部重复编号：这类编号在合同不同章节、附件、表格中可能反复出现。
# matcher 应结合 clause_path / parent_no / 页码 / 文本相似度处理，不能单独作为全局强锚点。
_LOCAL_REPEATED_NO_RE = re.compile(
    r'^(?:'
    r'\d{1,2}'                  # 1~99，例如 13
    r'|[（(]\d{1,2}[）)]'         # (1)~(99)
    r'|[一二三四五六七八九十百]+'  # 一、十、十一、二十三
    r')$'
)

# 附件相关关键词
_APPENDIX_KEYWORDS = re.compile(r'^附件[一二三四五六七八九十\d]+')
_APPENDIX_TOC_RE = re.compile(
    r'^(?:\d+|[一二三四五六七八九十]+)[\.、]'
    r'.*?(?:《[^》]+》|协议书|承诺书|清单|协议|合同|方案|说明|规范|标准|表|书)[；;。]?\s*$'
)


def infer_parent_no(clause_no: str) -> Optional[str]:
    """
    从条款编号推断直接父编号。

    规则：
    - 11.1 -> 11
    - 11.1.2 -> 11.1
    - 35.2 -> 35
    - 弱编号（1/2/(1)）-> None（需要上下文，此处保守返回 None）
    - 强锚点（一、第一条、附件1）-> None（顶级节点）
    """
    if not clause_no:
        return None
    no = clause_no.strip()

    # 小数编号：11.1 -> 11，11.1.2 -> 11.1
    m = re.match(r'^(\d+(?:\.\d+)+)$', no)
    if m:
        parts = no.rsplit('.', 1)
        return parts[0] if len(parts) == 2 else None

    # 弱编号：保守返回 None，由调用方结合上下文填充
    if _WEAK_NO_RE.match(no):
        return None

    # 其他强锚点（一、第一条、附件1）：顶级，无父
    return None


def infer_block_role(
    clause_no: Optional[str],
    title: Optional[str],
    text: str,
    context_stack: list[str],
) -> str:
    """
    粗分类条款角色。

    返回值：
    - appendix_toc：附件目录条目（短文本，含附件名称关键词，无正文）
    - appendix_body：附件正文（处于附件路径下）
    - table：表格或工程量清单
    - signature：签章页
    - body_clause：普通正文条款
    - unknown：无法判断
    """
    t = (text or "").strip()
    no = (clause_no or "").strip()
    title_str = (title or "").strip()

    if len(t) < 50 and re.search(r'签字|盖章|签章|授权代表|法定代表', t):
        return "signature"

    if re.search(r'工程量清单|单价|合价|数量|序号.*项目|项目.*序号', t):
        return "table"

    if len(t) < 60 and _APPENDIX_TOC_RE.match(t):
        return "appendix_toc"

    in_appendix = any(_APPENDIX_KEYWORDS.match(p) for p in context_stack)
    if in_appendix or _APPENDIX_KEYWORDS.match(no) or _APPENDIX_KEYWORDS.match(title_str):
        return "appendix_body"

    if no or title_str:
        return "body_clause"

    return "unknown"


def build_clause_path(
    clause_no: Optional[str],
    context_stack: list[str],
) -> list[str]:
    """
    根据当前条款编号和上下文栈构建 clause_path。

    弱编号（1/2/(1)）也 append 到路径末尾，但不写回 context_stack。
    不重复添加末尾已有的同一编号。
    """
    if not clause_no:
        return list(context_stack)
    path = list(context_stack)
    if not path or path[-1] != clause_no:
        path.append(clause_no)
    return path


def _is_high_level_anchor(no: str) -> bool:
    """判断是否是高层锚点（可以长期保留在 context_stack 中）。"""
    return bool(
        re.match(r"^第[一二三四五六七八九十百]+部分", no)
        or re.match(r"^[一二三四五六七八九十百]+", no)
        or re.match(r"^专用合同条款|通用合同条款", no)
        or _APPENDIX_KEYWORDS.match(no)
        or re.match(r"^第[一二三四五六七八九十百\d]+条", no)
    )


def _keep_high_level_context(stack: list[str]) -> list[str]:
    """从 stack 中只保留高层锚点，清除所有数字分支节点。"""
    return [s for s in stack if _is_high_level_anchor(s)]


def update_context_stack(
    stack: list[str],
    clause_no: str,
) -> list[str]:
    """
    根据新出现的条款编号更新上下文栈，维护"当前层级路径"。

    规则：
    1. 第X部分：最高层级，清空栈，只保留自己
    2. 一/二/三（中文章节）：保留最近的第X部分，清除其他，压入自己
    3. 附件X：重置为附件上下文
    4. 第X条（附件内条款）：保留最近的附件编号，压入自己
    5. 整数父条款（>=10）：只保留高层锚点，清除所有旧数字分支，压入自己
    6. 小数编号（11.1）：只保留高层锚点，追加 parent + 自己
    7. 弱编号（1~9 / (1)/(2)）：不更新栈
    """
    if not clause_no:
        return stack

    no = clause_no.strip()
    new_stack = list(stack)

    # 规则7：弱编号（括号编号 + 1~9 整数）不更新栈
    # 例外：如果栈里有小数编号，且当前整数大于栈里最近的整数父条款，视为新父条款
    is_bracket_weak = bool(re.match(r"^[（(]\d{1,2}[）)]$", no))
    is_small_int = bool(re.match(r"^\d+$", no)) and int(no) < 10
    if is_bracket_weak:
        return new_stack
    if is_small_int:
        # 找栈里最近的整数父条款
        recent_int = None
        for s in reversed(new_stack):
            if re.match(r"^\d+$", s):
                recent_int = int(s)
                break
        # 只有当前整数大于最近整数父条款时，才视为新父条款（如 3.3 后遇到 4）
        if recent_int is None or int(no) <= recent_int:
            return new_stack
        # 否则走规则5（整数父条款）

    # 规则1：第X部分
    if re.match(r"^第[一二三四五六七八九十百]+部分", no):
        return [no]

    # 规则3：附件X
    if _APPENDIX_KEYWORDS.match(no):
        return [no]

    # 规则2：中文章节（一、二、三）
    if re.match(r"^[一二三四五六七八九十百]+[、．.]?$", no) and re.match(r"^[一二三四五六七八九十百]+", no):
        base = [s for s in new_stack if re.match(r"^第[一二三四五六七八九十百]+部分", s)]
        base.append(no)
        return base

    # 规则4：第X条（附件内）
    if re.match(r"^第[一二三四五六七八九十百\d]+条", no):
        base = [s for s in new_stack if _APPENDIX_KEYWORDS.match(s)]
        base.append(no)
        return base

    # 规则6：小数编号（11.1、19.3.1）
    # 先清除所有旧数字分支，只保留高层锚点，再追加 parent + 自己
    if re.match(r"^\d+\.\d+", no):
        parent = infer_parent_no(no)
        base = _keep_high_level_context(new_stack)
        if parent:
            base.append(parent)
        if not base or base[-1] != no:
            base.append(no)
        return base

    # 规则5：整数父条款（>=10）
    # 清除所有旧数字分支，只保留高层锚点，压入自己
    if re.match(r"^\d+$", no):
        base = _keep_high_level_context(new_stack)
        base.append(no)
        return base

    # 其他强锚点
    if _STRONG_ANCHOR_RE.match(no):
        if not new_stack or new_stack[-1] != no:
            new_stack.append(no)
        return new_stack

    if not new_stack or new_stack[-1] != no:
        new_stack.append(no)
    return new_stack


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
    """
    判断编号是否是“潜在局部重复编号”。

    包括：
    - 纯数字 1~99，例如 1、9、13
    - 括号编号 (1)~(99)
    - 中文数字 一、十、十一、二十三

    不包括：
    - 小数子条款：11.1、19.3
    - 结构锚点：第十三条、第三部分、附件1

    这是 matcher 用的保守定义，不代表层级构造时 13 一定不是父条款。
    """
    if not clause_no:
        return True
    no = clause_no.strip().replace("（", "(").replace("）", ")").rstrip("、．. ")
    return bool(_LOCAL_REPEATED_NO_RE.match(no))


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
