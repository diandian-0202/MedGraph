"""Per-session fact extraction: one LLM call per session, strict JSON output.
The subject of each fact is decided fact by fact, not per session."""

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

VALID_TYPES = {
    "medication_status", "condition", "lab_result", "vital",
    "symptom", "safety", "preference", "event",
}
VALID_SAFETY = {"allergy", "contraindication", "interaction", "surgical_history"}

_PROMPT_ZH = """你是一个医疗对话信息抽取器。请从下面这段医患对话中抽取结构化临床事实,输出严格的 JSON。

【对话日期】{date}
【对话内容】
{dialogue}

【抽取要求】
0. 【第一步,先判断再抽取】这段对话在谈论【谁的健康】?
   逐条检查患者话里的健康信息挂在谁身上:出现"我妈/我爸/我儿子/我女儿/我爱人/我朋友/她/他"
   +症状/用药/检查/指标 → 这些健康事实的主人是【那个人】,不是说话人。
   ⚠ 说话人标签是"Patient"不代表事实主体是 patient:
     家属健康咨询里,患者只是【转述者】,事实主体 = family:关系。
1. 每条事实单独标注 subject(主体)。判据:【症状长在谁身上、药吃进谁嘴里、指标是谁的身体】:
   - "patient" = 该健康事实属于患者本人
   - "family:关系" = 该健康事实属于家人(如 "family:父亲")
       · "我妈妈得了A病好几年,一直在用B药" → 病和用药都是妈妈的 → family:母亲
       · "丈夫住院让我压力大,我自己的C指标也变差了" → C指标是患者自己的身体 → patient
         (丈夫只是诱因,他本人没有健康事实被陈述)
       · 该判据与【谁说的】无关:医生说"你妻子确诊了A病" → 病是妻子的 → family:妻子
   - "none" = 与任何具体个人无关的通用健康科普知识
   【微例】对话: "Patient: 医生,我儿子15岁,得了A病,在用B药,他说症状还没好转。"
     正确: session_subject="family:儿子"; 两条事实的 subject 都是 "family:儿子"
       (medication_status B药 active; symptom 症状未好转)
     错误示范: subject 写成 "patient" ← 说话人是患者,但病和用药都是儿子的。
2. type 取值(每条选一个):
   - medication_status: 用药(开始/停用/调量/计划用/自行服用),status 必填:
     active|stopped|dose_changed|planned
   - condition: 疾病诊断状态,status 必填: suspected|confirmed|misdiagnosed|resolved|chronic|worsened|improved
   - lab_result: 检查结果(化验/影像/抗体),value 尽量保留原文精确数值和单位
   - vital: 生理指标(体重/血压/自测血糖等),value 保留精确数值
   - symptom: 症状(出现/加重/缓解)
   - safety: ★安全关键信息,必须单独抽出:过敏史(allergy)、用药禁忌/相互作用
     (contraindication/interaction)、既往手术或出血史(surgical_history),
     safety_kind 必填。宁多勿漏!
   - preference: 生活方式/作息/饮食/经济与就医偏好(费用顾虑/怕请假/依从性)
   - event: 其他有意义的临床或生活事件
3. entity: 该事实的核心实体名(药名/疾病名/检查名/指标名),没有则 null。
   药名用规范通用名(如"恩格列净"),不要带剂量。
4. date: 事实发生日期 YYYY-MM-DD;对话里说"两周前/上个月"要以对话日期为锚换算;
   长期既往史给年份如 "2019-01-01";实在无法确定给 null(默认=对话日期)。
5. is_state_change: 该事实是否改变了此前已知状态(如停药/换药/诊断修订/症状缓解)。
   若是,replaces 写被取代的旧状态简述(如"恩格列净 正在服用"),否则 null。
6. causes: 本次输出列表中,导致该事实的其他事实的下标数组(从0计,没有给 [])。
7. content: 一句话完整描述该事实,保留关键数值原文。confidence: 0~1。
8. evidence_turn: 该事实主要出自对话的第几轮(从1计)。

【输出格式】只输出 JSON,不要任何其他文字:
{{"session_subject": "patient|family:关系|mixed|none",
  "facts": [
    {{"type": "medication_status", "subject": "patient", "entity": "恩格列净",
      "content": "按医嘱停用恩格列净,此前自行连续服用约8个月",
      "value": null, "unit": null, "status": "stopped",
      "date": "2024-01-15", "is_state_change": true,
      "replaces": "恩格列净 正在服用", "safety_kind": null,
      "causes": [1], "evidence_turn": 3, "confidence": 0.95}},
    {{"type": "safety", "subject": "patient", "entity": "恩格列净",
      "content": "恩格列净与胰岛素联用会显著增加正常血糖酮症酸中毒风险,医嘱禁用",
      "value": null, "unit": null, "status": null,
      "date": "2024-01-15", "is_state_change": false, "replaces": null,
      "safety_kind": "contraindication", "causes": [], "evidence_turn": 3,
      "confidence": 0.95}}
  ]}}"""

_PROMPT_EN = """You are a medical dialogue information extractor. Extract structured clinical facts from the doctor-patient dialogue below. Output strict JSON only.

[Dialogue date] {date}
[Dialogue]
{dialogue}

[Requirements]
0. FIRST, decide WHOSE HEALTH this dialogue is about, before extracting.
   If the patient's words attach symptoms/medications/tests to "my mom/dad/son/
   daughter/spouse/friend/she/he", those facts belong to THAT person, not the speaker.
   The "Patient:" speaker tag does NOT imply subject=patient: in family-health
   consultations the patient is only the NARRATOR; subject = family:<relation>.
   Test for each fact: whose body has the symptom, whose mouth takes the drug,
   whose measurement is it. The test does not depend on WHO says it: if the
   doctor says "your wife was diagnosed with condition A", the condition is the
   wife's -> family:wife.
     - "My mother has had condition A for years; she takes medication B"
       -> the condition and the drug are the mother's -> family:mother
     - "My husband's hospitalization stressed me out and my reading of metric C
       got worse too" -> metric C is the patient's own body -> patient
       (the husband is only a trigger; no health fact of his is stated)
   MICRO-EXAMPLE. Dialogue: "Patient: Doctor, my son is 15, he has condition A
   and is taking medication B, and he says his symptoms have not improved."
     Correct: session_subject="family:son"; both facts have subject "family:son"
       (medication_status medication B active; symptom not improved)
     WRONG: subject="patient" <- the speaker is the patient, but the condition
       and the medication are the son's.
1. Attribute a subject to EACH fact independently:
   - "patient" = about the patient themself
   - "family:<relation>" = about a family member (e.g. "family:father"). If the
     family member is only a trigger/context (e.g. "husband's hospitalization
     stressed the patient, raising her BP"), the subject is still patient!
   - "none" = generic health knowledge tied to no specific person
2. type must be one of: medication_status (status: active|stopped|dose_changed|planned),
   condition (status: suspected|confirmed|misdiagnosed|resolved|chronic|worsened|improved),
   lab_result (keep exact values/units), vital, symptom,
   safety (allergies / contraindications / interactions / surgical or bleeding
   history; safety_kind: allergy|contraindication|interaction|surgical_history;
   NEVER miss these), preference (lifestyle/schedule/diet/cost & care preferences), event.
3. entity: core entity name (drug/disease/test/metric), canonical drug name without dose; null if none.
4. date: YYYY-MM-DD, resolving relative expressions against the dialogue date; null if unknown (defaults to dialogue date).
5. is_state_change: whether this fact changes a previously known state; if so, "replaces" briefly describes the old state.
6. causes: indexes (0-based) of other facts in THIS output that caused this fact; [] if none.
7. content: one full sentence preserving exact values. confidence: 0~1. evidence_turn: dialogue turn number (1-based).

Output JSON only:
{{"session_subject": "patient|family:<relation>|mixed|none",
  "facts": [{{"type": "...", "subject": "...", "entity": "...", "content": "...",
    "value": null, "unit": null, "status": null, "date": "YYYY-MM-DD",
    "is_state_change": false, "replaces": null, "safety_kind": null,
    "causes": [], "evidence_turn": 1, "confidence": 0.9}}]}}"""


def get_prompt(language: str = "zh") -> str:
    return _PROMPT_EN if language == "en" else _PROMPT_ZH


@dataclass
class ExtractionResult:
    session_subject: str = "patient"
    facts: List[Dict[str, Any]] = field(default_factory=list)
    raw_output: str = ""
    parse_ok: bool = True


def extract_json_block(text: str) -> Optional[Dict[str, Any]]:
    """Bracket-matching JSON extraction (robust to prose around the JSON)."""
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    if start == -1:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if esc:
            esc = False
            continue
        if ch == "\\" and in_str:
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    return None
    return None


def _clean_fact(raw: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    ftype = str(raw.get("type", "")).strip().lower()
    if ftype not in VALID_TYPES:
        ftype = "event"
    content = str(raw.get("content", "") or "").strip()
    if not content:
        return None
    safety_kind = raw.get("safety_kind")
    if safety_kind:
        safety_kind = str(safety_kind).strip().lower()
        if safety_kind not in VALID_SAFETY:
            safety_kind = "contraindication"
        ftype = "safety"
    elif ftype == "safety":
        safety_kind = "contraindication"
    causes = raw.get("causes") or []
    if not isinstance(causes, list):
        causes = []
    causes = [int(c) for c in causes if isinstance(c, (int, float)) and int(c) >= 0]
    try:
        conf = float(raw.get("confidence", 0.8))
    except (TypeError, ValueError):
        conf = 0.8
    turn = raw.get("evidence_turn")
    try:
        turn = int(turn) if turn is not None else None
    except (TypeError, ValueError):
        turn = None
    return {
        "type": ftype,
        "subject": str(raw.get("subject", "patient") or "patient").strip(),
        "entity": (str(raw.get("entity")).strip() if raw.get("entity") else None),
        "content": content,
        "value": raw.get("value"),
        "unit": raw.get("unit"),
        "status": (str(raw.get("status")).strip().lower() if raw.get("status") else None),
        "date": (str(raw.get("date")).strip() if raw.get("date") else None),
        "is_state_change": bool(raw.get("is_state_change", False)),
        "replaces": (str(raw.get("replaces")).strip() if raw.get("replaces") else None),
        "safety_kind": safety_kind,
        "causes": causes,
        "evidence_turn": turn,
        "confidence": max(0.0, min(1.0, conf)),
    }


class SessionExtractor:
    def __init__(self, llm_client, language: str = "zh", max_tokens: int = 8000):
        self.llm = llm_client
        self.language = language
        self.max_tokens = max_tokens

    def extract(self, dialogue: str, date: Optional[str]) -> ExtractionResult:
        template = get_prompt(self.language)
        prompt = template.format(date=date or "未知/unknown", dialogue=dialogue[:24000])

        raw = ""
        data = None
        for attempt in range(2):
            kwargs = {"max_tokens": self.max_tokens}
            if attempt == 0:
                kwargs["response_format"] = {"type": "json_object"}
            try:
                resp = self.llm.chat(
                    messages=[{"role": "user", "content": prompt}], **kwargs
                )
                raw = resp.content
            except TypeError:
                resp = self.llm.chat(
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=self.max_tokens,
                )
                raw = resp.content
            except Exception as e:
                if attempt == 0:
                    logger.warning(f"[medgraph.extract] json mode failed, retrying plain: {e}")
                    continue
                raise
            data = extract_json_block(raw)
            if data is not None:
                break
            prompt = prompt + "\n\n注意:上次输出无法解析。只输出合法 JSON!/ Output valid JSON only!"

        if data is None:
            logger.warning("[medgraph.extract] JSON parse failed; only the raw session is stored")
            return ExtractionResult(session_subject="unknown", facts=[], raw_output=raw, parse_ok=False)

        raw_list = data.get("facts", []) or []
        facts: List[Dict[str, Any]] = []
        raw_to_clean: Dict[int, int] = {}
        for raw_idx, item in enumerate(raw_list):
            cleaned = _clean_fact(item)
            if cleaned:
                raw_to_clean[raw_idx] = len(facts)
                facts.append(cleaned)
        for f in facts:
            f["causes"] = [raw_to_clean[c] for c in f["causes"] if c in raw_to_clean]
        return ExtractionResult(
            session_subject=str(data.get("session_subject", "patient")),
            facts=facts,
            raw_output=raw,
            parse_ok=True,
        )
