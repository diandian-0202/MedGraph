"""MedGraph agent.

Memory building (one extraction call per session): store the raw session, extract
facts with their subjects, resolve entities, link state chains and causal edges,
and index the facts.

Question answering (one answer call per question, the same for every question):
patient profile, chain-level retrieval over the patient's facts, source snippets,
and a raw-dialogue fallback when few facts are found.
"""

import hashlib
import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from methods.base import AgentResponse, BaseAgent, MemoryBuildResult
from methods.medgraph.embedder import make_embedder
from methods.medgraph.extract import ExtractionResult, SessionExtractor
from methods.medgraph.profile import render_profile
from methods.medgraph.resolve import resolve_entity, resolve_subject
from methods.medgraph.retrieve import Retriever
from methods.medgraph.router import extract_core_question
from methods.medgraph.store import GraphStore, STATEFUL_FTYPES, normalize_date
from utils.llm_client import create_llm_client, format_messages

logger = logging.getLogger(__name__)

_DATE_LINE_RE = re.compile(r"^\[(.+?)\]\s*$", re.M)
_TURN_SPLIT_RE = re.compile(r"^(Patient|Doctor|患者|医生)\s*[:：]\s*", re.M)
_DATE_PAT = re.compile(r"\d{4}[-/年.]\d{1,2}([-/月.]\d{1,2})?日?")


class MedGraphAgent(BaseAgent):
    METHOD_TYPE = "medgraph"

    def __init__(
        self,
        model: str = "gpt-5.1",
        temperature: float = 0.3,
        max_tokens: int = 10000,
        provider: str = "openai",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        fallback_k: int = 4,
        min_struct_evidence: int = 2,
        language: str = "zh",
        working_dir: Optional[str] = None,
        embedding_provider: str = "local",
        embedding_model: str = "models/bge-small-zh-v1.5",
        embedding_api_key: Optional[str] = None,
        embedding_base_url: Optional[str] = None,
        extract_model: Optional[str] = None,
        extract_max_tokens: int = 8000,
        use_subject_isolation: bool = True,
        use_profile: bool = True,
        use_state_chain: bool = True,
        use_fallback: bool = True,
        **kwargs,
    ):
        super().__init__(model=model, temperature=temperature, max_tokens=max_tokens, **kwargs)
        self.provider = provider
        self.api_key = api_key
        self.base_url = base_url
        self.language = language
        self.working_dir = working_dir or os.path.join("outputs", "medgraph_store")
        self.fallback_k = fallback_k
        self.min_struct_evidence = min_struct_evidence

        self.embedding_provider = embedding_provider
        self.embedding_model = embedding_model
        self.embedding_api_key = embedding_api_key or api_key
        self.embedding_base_url = embedding_base_url
        self.extract_model = extract_model or model
        self.extract_max_tokens = extract_max_tokens

        self.use_subject_isolation = use_subject_isolation
        self.use_profile = use_profile
        self.use_state_chain = use_state_chain
        self.use_fallback = use_fallback

        self._llm = None
        self._extract_llm = None
        self._embedder = None
        self._extractor: Optional[SessionExtractor] = None

        self.store: Optional[GraphStore] = None
        self.retriever: Optional[Retriever] = None
        self._session_counter = 0

    @property
    def llm(self):
        if self._llm is None:
            self._llm = create_llm_client(
                provider=self.provider, model=self.model,
                temperature=self.temperature, max_tokens=self.max_tokens,
                api_key=self.api_key, base_url=self.base_url,
            )
        return self._llm

    @property
    def extract_llm(self):
        """The extraction model; MEDGRAPH_EXTRACT_BASE_URL / MEDGRAPH_EXTRACT_API_KEY
        point it to a separate endpoint (e.g. a locally served open model)."""
        if self._extract_llm is None:
            if self.extract_model == self.model:
                self._extract_llm = self.llm
            else:
                ex_base = os.environ.get("MEDGRAPH_EXTRACT_BASE_URL") or self.base_url
                ex_key = (os.environ.get("MEDGRAPH_EXTRACT_API_KEY") or "EMPTY") \
                    if os.environ.get("MEDGRAPH_EXTRACT_BASE_URL") else self.api_key
                self._extract_llm = create_llm_client(
                    provider=self.provider, model=self.extract_model,
                    temperature=0.1, max_tokens=self.extract_max_tokens,
                    api_key=ex_key, base_url=ex_base,
                )
        return self._extract_llm

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = make_embedder(
                provider=self.embedding_provider, model=self.embedding_model,
                api_key=self.embedding_api_key, base_url=self.embedding_base_url,
            )
        return self._embedder

    @property
    def extractor(self) -> SessionExtractor:
        if self._extractor is None:
            self._extractor = SessionExtractor(
                self.extract_llm, language=self.language,
                max_tokens=self.extract_max_tokens,
            )
        return self._extractor

    def _db_path(self, context_id: Optional[int]) -> str:
        cid = context_id if context_id is not None else 0
        return os.path.join(self.working_dir, f"medgraph_p{cid}.db")

    def _open_context(self, context_id: Optional[int]) -> None:
        if self.store is not None:
            self.store.close()
        self.store = GraphStore(self._db_path(context_id), fresh=True, language=self.language)
        self.retriever = Retriever(
            self.store, self.embedder,
            subject_isolation=self.use_subject_isolation, language=self.language,
        )
        self._session_counter = 0
        self._memory_chunks = []
        self._is_initialized = True

    def set_context_id(self, context_id: int) -> None:
        changed = context_id != self._context_id
        super().set_context_id(context_id)
        if changed or self.store is None:
            self._open_context(context_id)

    def _ensure_open(self) -> None:
        if self.store is None:
            self._open_context(self._context_id)

    def reset(self) -> None:
        if self.store is not None:
            self.store.close()
        self.store = None
        self.retriever = None
        self._session_counter = 0
        super().reset()

    @staticmethod
    def parse_memorize_text(text: str) -> Tuple[Optional[str], str, bool, str]:
        """Split the session text into (date, dialogue, is_consultation_header, header)."""
        header, date, is_noise = "", None, False
        m = _DATE_LINE_RE.search(text)
        body = text
        if m:
            header = m.group(1).strip()
            body = text[m.end():].strip()
            date = normalize_date(header)
            if date is None and "consultation record" in header.lower():
                is_noise = True
        return date, body, is_noise, header

    @staticmethod
    def split_turns(body: str) -> List[Dict[str, str]]:
        turns: List[Dict[str, str]] = []
        matches = list(_TURN_SPLIT_RE.finditer(body))
        for i, m in enumerate(matches):
            role_raw = m.group(1)
            role = "Patient" if role_raw in ("Patient", "患者") else "Doctor"
            end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
            text = body[m.end():end].strip()
            if text:
                turns.append({"role": role, "text": text})
        if not turns and body.strip():
            turns.append({"role": "Patient", "text": body.strip()})
        return turns

    def _extract_cache_path(self, body: str) -> str:
        h = hashlib.sha256(body.encode("utf-8")).hexdigest()[:20]
        cache_dir = os.path.join(self.working_dir, "extract_cache", self.extract_model)
        os.makedirs(cache_dir, exist_ok=True)
        return os.path.join(cache_dir, f"{h}.json")

    def _extract_cached(self, body: str, date: Optional[str]) -> ExtractionResult:
        path = self._extract_cache_path(body)
        if os.path.exists(path):
            try:
                data = json.load(open(path, encoding="utf-8"))
                return ExtractionResult(
                    session_subject=data.get("session_subject", "patient"),
                    facts=data.get("facts", []),
                    raw_output="[cached]",
                    parse_ok=True,
                )
            except Exception as e:
                logger.warning(f"[medgraph] extract cache read failed ({e}), re-extracting")
        extraction = self.extractor.extract(body, date)
        if extraction.parse_ok:
            try:
                json.dump(
                    {"session_subject": extraction.session_subject, "facts": extraction.facts},
                    open(path, "w", encoding="utf-8"), ensure_ascii=False,
                )
            except Exception as e:
                logger.warning(f"[medgraph] extract cache write failed: {e}")
        return extraction

    @staticmethod
    def _numbers(*texts: Optional[str]) -> set:
        nums = set()
        for t in texts:
            if not t:
                continue
            t = _DATE_PAT.sub(" ", str(t))
            nums.update(re.findall(r"\d+(?:\.\d+)?", t))
        return nums

    def _is_pure_repetition(self, tail, f: Dict[str, Any]) -> bool:
        """A repeated mention: same status as the chain tail and no new number."""
        if (tail["status"] or None) != (f["status"] or None):
            return False
        try:
            tail_attrs = json.loads(tail["attrs"] or "{}")
        except Exception:
            tail_attrs = {}
        tail_nums = self._numbers(tail["content"], str(tail_attrs.get("value") or ""))
        new_nums = self._numbers(f["content"], str(f.get("value") or ""))
        return new_nums <= tail_nums

    def memorize(self, text: str, is_last_session: bool = False, **kwargs) -> MemoryBuildResult:
        self._ensure_open()
        start = time.time()

        date, body, noise_hdr, header = self.parse_memorize_text(text)
        turns = self.split_turns(body)
        self._session_counter += 1
        sidx = self._session_counter

        self.store.add_session(sidx, date, header, noise_hdr, turns, body)
        self.store.update_latest_date(date)
        if self.use_fallback:
            self.retriever.index_session_turns(sidx, date, turns)

        extraction = self._extract_cached(body, date)

        stored: List[Dict[str, Any]] = []
        idx_to_fact_id: Dict[int, int] = {}
        merged_repetitions = 0
        for i, f in enumerate(extraction.facts):
            subject_id, is_patient = resolve_subject(self.store, f["subject"])
            if subject_id is None:
                continue

            entity_id = None
            if f["entity"]:
                entity_id = resolve_entity(self.store, f["type"], f["entity"])

            event_date = normalize_date(f["date"]) or date
            chained = self.use_state_chain and f["type"] in STATEFUL_FTYPES and entity_id is not None

            if chained:
                tail = self.store.state_tail(entity_id, subject_id, f["type"])
                if tail is not None and self._is_pure_repetition(tail, f):
                    self.store.refresh_state_mention(tail["fact_id"], event_date, sidx)
                    idx_to_fact_id[i] = tail["fact_id"]
                    merged_repetitions += 1
                    continue

            attrs = {k: f[k] for k in ("value", "unit", "replaces") if f.get(k)}
            fact_id = self.store.add_fact(
                ftype=f["type"], subject_id=subject_id, content=f["content"],
                entity_id=entity_id, attrs=attrs, status=f["status"],
                event_date=event_date, session_idx=sidx,
                evidence_turn=f["evidence_turn"], safety_kind=f["safety_kind"],
                low_conf=f["confidence"] < 0.5,
            )
            idx_to_fact_id[i] = fact_id

            if chained:
                tail = None
                for r in self.store.state_chain(entity_id, subject_id, f["type"]):
                    if r["fact_id"] != fact_id and r["superseded_by"] is None:
                        tail = r
                if tail is not None:
                    self.store.link_supersedes(fact_id, tail["fact_id"])

            ent_name = f["entity"] or ""
            self.retriever.index_fact(fact_id, f"{ent_name} {f['content']} {f['status'] or ''}", subject_id)

            row = self.store.get_fact(fact_id)
            self._memory_chunks.append(self.store.render_fact(row))
            stored.append({
                "fact_id": fact_id, "type": f["type"], "subject": f["subject"],
                "entity": f["entity"], "content": f["content"],
                "status": f["status"], "date": event_date,
            })

        for i, f in enumerate(extraction.facts):
            if i not in idx_to_fact_id:
                continue
            for c in f["causes"]:
                if c in idx_to_fact_id and c != i:
                    self.store.add_causal(idx_to_fact_id[c], idx_to_fact_id[i])

        self.store.commit()

        return MemoryBuildResult(
            success=True,
            method=self.METHOD_TYPE,
            action="graph_update",
            input_content=text[:500],
            stored_content="; ".join(s["content"][:40] for s in stored[:5]),
            memory_entries=stored,
            chunk_count=self.store.fact_count(),
            time_cost=time.time() - start,
            extraction_result=extraction.raw_output[:1500],
            all_passages=[{"content": self.store.render_fact(self.store.get_fact(s["fact_id"]))} for s in stored],
            extra={
                "session_idx": sidx, "session_date": date,
                "extraction_parse_ok": extraction.parse_ok,
                "facts_stored": len(stored),
                "facts_merged_repetitions": merged_repetitions,
            },
        )

    def _build_evidence(self, core: str) -> Tuple[List[str], Dict[str, Any]]:
        zh = self.language != "en"
        blocks: List[str] = []
        meta: Dict[str, Any] = {}

        anchor = self.store.latest_date
        if anchor:
            blocks.append(f"[当前记忆截止日期] {anchor}" if zh else f"[Memory cutoff date] {anchor}")

        if self.use_profile:
            prof = render_profile(self.store, language=self.language)
            blocks.append(("[患者档案]\n" if zh else "[Patient profile]\n") + prof)

        fact_lines, snippets = self.retriever.read(core)
        if fact_lines:
            blocks.append(("[相关记忆事实]\n" if zh else "[Relevant memory facts]\n") + "\n".join(fact_lines))
        if snippets:
            blocks.append(("[相关原文片段]\n" if zh else "[Related source snippets]\n") + "\n".join(snippets))

        meta["struct_evidence_count"] = len(fact_lines)
        if self.use_fallback and len(fact_lines) < self.min_struct_evidence:
            raw = self.retriever.fallback_l1(core, k=self.fallback_k)
            if raw:
                meta["fallback_used"] = True
                blocks.append(("[原始对话检索(兜底)]\n" if zh else "[Raw dialogue retrieval (fallback)]\n") + "\n".join(raw))
        return blocks, meta

    def query(self, question: str, system_message: Optional[str] = None, **kwargs) -> AgentResponse:
        self._ensure_open()
        start = time.time()
        core = extract_core_question(question) or question
        blocks, meta = self._build_evidence(core)
        zh = self.language != "en"

        evidence = "\n\n".join(blocks) if blocks else ("(记忆库为空)" if zh else "(memory is empty)")
        preamble = (
            "以下是从该患者长期记忆库中检索到的结构化信息,请把它作为“检索到的相关对话记录/记忆”来回答后面的问题。"
            "若信息不足请明确说明,不要编造。\n\n"
            if zh else
            "Below is structured information retrieved from this patient's long-term memory store. "
            "Treat it as the retrieved memory when answering. If it is insufficient, say so explicitly - do not fabricate.\n\n"
        )
        prompt = preamble + evidence + "\n\n====\n\n" + question

        resp = self.llm.chat(messages=format_messages(prompt, system_message))
        return AgentResponse(
            output=resp.content.strip(),
            query_time=time.time() - start,
            retrieved_count=meta.get("struct_evidence_count", 0),
            retrieved_memories=[{"content": b} for b in blocks],
            extra=meta,
        )

    def get_info(self) -> Dict[str, Any]:
        info = super().get_info()
        info.update({
            "language": self.language,
            "graph_facts": self.store.fact_count() if self.store else 0,
            "graph_sessions": self.store.session_count() if self.store else 0,
            "ablation": {
                "subject_isolation": self.use_subject_isolation,
                "profile": self.use_profile,
                "state_chain": self.use_state_chain,
                "fallback": self.use_fallback,
            },
        })
        return info
