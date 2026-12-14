"""Indexes over the fact graph and raw dialogue, and fact rendering for the read path."""

from typing import Dict, List, Optional, Tuple

from methods.medgraph.embedder import BM25Index, VectorIndex, rrf_fuse
from methods.medgraph.store import (
    FTYPE_CONDITION, FTYPE_MED, FTYPE_LAB, FTYPE_VITAL, GraphStore,
)


class Retriever:
    def __init__(self, store: GraphStore, embedder, subject_isolation: bool = True, language: str = "zh"):
        self.store = store
        self.subject_isolation = subject_isolation
        self.zh = language != "en"

        self.fact_vec = VectorIndex(embedder)
        self.fact_bm25 = BM25Index()
        self._fact_subject: Dict[int, int] = {}

        self.l1_vec = VectorIndex(embedder)
        self.l1_bm25 = BM25Index()
        self._l1_text: Dict[int, str] = {}

    def index_fact(self, fact_id: int, text: str, subject_id: int) -> None:
        self.fact_vec.add(fact_id, text)
        self.fact_bm25.add(fact_id, text)
        self._fact_subject[fact_id] = subject_id

    def index_session_turns(self, session_idx: int, date: Optional[str], turns: List[Dict[str, str]]) -> None:
        """Index patient-doctor turn pairs of the raw dialogue (used as a fallback)."""
        for i in range(0, len(turns), 2):
            chunk = turns[i:i + 2]
            text = " ".join(f"{t.get('role','')}: {t.get('text','')}" for t in chunk)
            doc_id = session_idx * 10000 + i
            rendered = f"({date or 'N/A'}, session#{session_idx}) {text}"
            self._l1_text[doc_id] = rendered
            self.l1_vec.add(doc_id, text)
            self.l1_bm25.add(doc_id, text)

    def fallback_l1(self, query: str, k: int = 4) -> List[str]:
        fused = rrf_fuse(
            [self.l1_vec.search(query, k * 2), self.l1_bm25.search(query, k * 2)], k=k
        )
        return [self._l1_text[doc_id] for doc_id, _ in fused if doc_id in self._l1_text]

    def read(self, query: str) -> Tuple[List[str], List[str]]:
        from methods.medgraph.read_path import read
        return read(self, query)

    def render(self, row) -> str:
        """One evidence line for a fact; lab and vital values on a chain are marked as latest or superseded."""
        text = self.store.render_fact(row)
        if row["ftype"] in (FTYPE_LAB, FTYPE_VITAL):
            if row["superseded_by"] is None and row["supersedes"] is not None:
                text += "  ←该指标当前最新值" if self.zh else "  <- CURRENT latest value of this metric"
            elif row["superseded_by"] is not None:
                text += "  (历史值,已被更新)" if self.zh else "  (historical, superseded)"
        return text

    def unit_label(self, key) -> str:
        if not isinstance(key, tuple) or key[0] != "chain":
            return "[单条记录]" if self.zh else "[single record]"
        _, eid, _sid, ftype = key
        ent = self.store.get_entity(eid)
        name = ent["name"] if ent else "?"
        label = {
            FTYPE_MED: "用药链", FTYPE_CONDITION: "诊断链",
            FTYPE_LAB: "检查链", FTYPE_VITAL: "指标链",
        }.get(ftype, ftype) if self.zh else ftype
        return f"[{name} · {label}]"
