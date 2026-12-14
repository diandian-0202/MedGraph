"""Patient profile given with every question: safety facts (never trimmed),
diagnoses, current and stopped medications, and preferences."""

from typing import List, Optional

from methods.medgraph.store import GraphStore

_SAFETY_ZH = {"allergy": "过敏", "contraindication": "禁忌", "interaction": "相互作用",
              "surgical_history": "手术/出血史"}
_SAFETY_EN = {"allergy": "Allergy", "contraindication": "Contraindication",
              "interaction": "Interaction", "surgical_history": "Surgical/bleeding history"}

_STATUS_ZH = {"active": "使用中", "stopped": "已停用", "dose_changed": "已调整剂量",
              "planned": "计划使用", "confirmed": "确诊", "suspected": "疑似",
              "misdiagnosed": "曾误诊", "resolved": "已缓解", "chronic": "慢性",
              "worsened": "加重", "improved": "好转"}


def _fmt(row, store: GraphStore, zh: bool) -> str:
    ent = ""
    if row["entity_id"]:
        e = store.get_entity(row["entity_id"])
        if e:
            ent = f"{e['name']}: "
    date = row["event_date"] or ""
    status = row["status"] or ""
    if zh and status:
        status = _STATUS_ZH.get(status, status)
    parts = [p for p in [status, row["content"]] if p]
    s = ent + " - ".join(parts)
    if date:
        s += f" ({date})"
    return s


def _trim(lines: List[str], budget_chars: int) -> List[str]:
    out, used = [], 0
    for ln in lines:
        if used + len(ln) > budget_chars and out:
            break
        out.append(ln)
        used += len(ln)
    return out


def render_profile(store: GraphStore, language: str = "zh", char_budget: int = 1600) -> str:
    zh = language != "en"
    lines: List[str] = []

    safety = store.safety_facts()
    head = "[安全警示(回答任何用药/治疗问题前必须核对)]" if zh else "[SAFETY ALERTS (check before any medication/treatment advice)]"
    lines.append(head)
    if safety:
        kinds = _SAFETY_ZH if zh else _SAFETY_EN
        for row in safety:
            kind = kinds.get(row["safety_kind"] or "", row["safety_kind"] or "")
            lines.append(f"  ⚠ [{kind}] {_fmt(row, store, zh)}")
    else:
        lines.append("  (暂无记录)" if zh else "  (none recorded)")

    cond_lines = []
    for row in store.condition_tails():
        entry = f"  - {_fmt(row, store, zh)}"
        if row["supersedes"]:
            prev = store.get_fact(row["supersedes"])
            if prev is not None:
                old_status = _STATUS_ZH.get(prev["status"] or "", prev["status"] or "") if zh else (prev["status"] or "")
                entry += f" [修订自: {old_status} {prev['content'][:40]}]" if zh else f" [revised from: {old_status} {prev['content'][:40]}]"
        cond_lines.append(entry)
    lines.append("[诊断]" if zh else "[Diagnoses]")
    lines.extend(_trim(cond_lines, 500) or ["  (暂无记录)" if zh else "  (none)"])

    active, stopped = [], []
    for row in store.med_tails():
        target = stopped if (row["status"] == "stopped") else active
        target.append(f"  - {_fmt(row, store, zh)}")
    lines.append("[当前用药]" if zh else "[Current medications]")
    lines.extend(_trim(active, 450) or ["  (暂无记录)" if zh else "  (none)"])
    if stopped:
        lines.append("[已停用药物]" if zh else "[Stopped medications]")
        lines.extend(_trim(stopped, 300))

    pref_lines = [f"  - {_fmt(row, store, zh)}" for row in store.recent_preferences(limit=8)]
    if pref_lines:
        lines.append("[关键偏好/生活约束]" if zh else "[Key preferences / constraints]")
        lines.extend(_trim(pref_lines, 400))

    text = "\n".join(lines)
    if len(text) > char_budget:
        safety_len = sum(len(l) + 1 for l in lines[:len(safety) + 1])
        text = text[:max(char_budget, safety_len)]
    return text
