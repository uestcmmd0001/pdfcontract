from __future__ import annotations

"""Key-field evidence helpers used by result assembly."""

_KEY_FIELD_LABELS = {
    "amount": "金额",
    "date": "日期",
    "percentage": "百分比/税率",
    "contract_no": "合同编号",
    "party": "合同主体",
    "period": "期限",
    "rate": "费率/税率",
}
_HIGH_SENSITIVITY_FIELDS = {"amount", "date", "percentage", "contract_no", "party", "period", "rate"}


def _has_key_field_conflict(evidence_items) -> bool:
    return any(_is_key_field_conflict(item) for item in evidence_items or [])


def _has_high_sensitivity_field(evidence_items) -> bool:
    return any(_evidence_field(item) in _HIGH_SENSITIVITY_FIELDS for item in evidence_items or [])


def _is_key_field_conflict(item) -> bool:
    field = _evidence_field(item)
    if field not in _HIGH_SENSITIVITY_FIELDS:
        return False
    left_value = _evidence_value(item, "left_value")
    right_value = _evidence_value(item, "right_value")
    return bool(left_value and right_value and left_value != right_value)


def _evidence_field(item) -> str:
    if hasattr(item, "__dataclass_fields__"):
        return getattr(item, "field", "") or ""
    if isinstance(item, dict):
        return item.get("field") or ""
    return ""


def _evidence_value(item, name: str) -> str:
    if hasattr(item, "__dataclass_fields__"):
        return getattr(item, name, "") or ""
    if isinstance(item, dict):
        return item.get(name) or ""
    return ""


def _key_field_diff_type(evidence_items, fallback: str) -> str:
    fields = {_evidence_field(item) for item in evidence_items or [] if _is_key_field_conflict(item)}
    if fields:
        labels = [_KEY_FIELD_LABELS.get(field, field) for field in sorted(fields)]
        return "关键字段变化/" + "、".join(labels)
    return fallback or "关键字段变化"


def _key_field_summary(evidence_items, fallback: str) -> str:
    parts = []
    for item in evidence_items or []:
        if not _is_key_field_conflict(item):
            continue
        field = _evidence_field(item)
        label = _KEY_FIELD_LABELS.get(field, field)
        left_value = _evidence_value(item, "left_value")
        right_value = _evidence_value(item, "right_value")
        parts.append(f"{label}: 左侧={left_value}，右侧={right_value}")
    if not parts:
        return fallback
    return "关键字段存在明确差异，需作为合同差异重点复核：" + "；".join(parts)


