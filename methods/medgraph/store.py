"""SQLite store for raw sessions and the clinical fact graph.

State changes never overwrite: a new fact is linked to its predecessor via
`supersedes`, and the predecessor's validity interval is closed.
"""

import json
import os
import re
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

FTYPE_MED = "medication_status"
FTYPE_CONDITION = "condition"
FTYPE_LAB = "lab_result"
FTYPE_VITAL = "vital"
FTYPE_SYMPTOM = "symptom"
FTYPE_SAFETY = "safety"
FTYPE_PREFERENCE = "preference"
FTYPE_EVENT = "event"

ALL_FTYPES = {
    FTYPE_MED, FTYPE_CONDITION, FTYPE_LAB, FTYPE_VITAL,
    FTYPE_SYMPTOM, FTYPE_SAFETY, FTYPE_PREFERENCE, FTYPE_EVENT,
}

STATEFUL_FTYPES = {FTYPE_MED, FTYPE_CONDITION, FTYPE_LAB, FTYPE_VITAL}

PATIENT = "patient"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_idx  INTEGER PRIMARY KEY,
    date         TEXT,
    header       TEXT,
    is_noise_hdr INTEGER DEFAULT 0,
    turns_json   TEXT,
    raw_text     TEXT
);
CREATE TABLE IF NOT EXISTS persons (
    person_id INTEGER PRIMARY KEY AUTOINCREMENT,
    relation  TEXT UNIQUE,
    aliases   TEXT DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS entities (
    entity_id INTEGER PRIMARY KEY AUTOINCREMENT,
    etype     TEXT,
    name      TEXT,
    aliases   TEXT DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS facts (
    fact_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    ftype         TEXT,
    subject_id    INTEGER,
    entity_id     INTEGER,
    content       TEXT,
    attrs         TEXT DEFAULT '{}',
    status        TEXT,
    event_date    TEXT,
    valid_from    TEXT,
    valid_to      TEXT,
    session_idx   INTEGER,
    evidence_turn INTEGER,
    supersedes    INTEGER,
    superseded_by INTEGER,
    safety_kind   TEXT,
    low_conf      INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS causal_edges (
    src_fact INTEGER,
    dst_fact INTEGER,
    relation TEXT DEFAULT 'led_to'
);
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
CREATE INDEX IF NOT EXISTS idx_facts_subject ON facts(subject_id);
CREATE INDEX IF NOT EXISTS idx_facts_entity  ON facts(entity_id);
CREATE INDEX IF NOT EXISTS idx_facts_type    ON facts(ftype);
CREATE INDEX IF NOT EXISTS idx_causal_src    ON causal_edges(src_fact);
CREATE INDEX IF NOT EXISTS idx_causal_dst    ON causal_edges(dst_fact);
"""

_DATE_RE = re.compile(r"(\d{4})[-/年.](\d{1,2})[-/月.](\d{1,2})")
_YM_RE = re.compile(r"(\d{4})[-/年.](\d{1,2})月?")


def _valid_ymd(y: int, mo: int, d: int) -> bool:
    return 1900 <= y <= 2100 and 1 <= mo <= 12 and 1 <= d <= 31


def normalize_date(raw: Optional[str]) -> Optional[str]:
    """Normalize a date string to YYYY-MM-DD; None if it cannot be parsed."""
    if not raw:
        return None
    raw = str(raw).strip()
    m = _DATE_RE.search(raw)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if _valid_ymd(y, mo, d):
            return f"{y:04d}-{mo:02d}-{d:02d}"
    m = _YM_RE.search(raw)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
        if _valid_ymd(y, mo, 1):
            return f"{y:04d}-{mo:02d}-01"
    m = re.search(r"\b(19\d{2}|20\d{2})\b(?!\s*[%元mg])", raw)
    if m:
        return f"{int(m.group(1)):04d}-01-01"
    return None


class GraphStore:
    """One store per persona (context)."""

    def __init__(self, db_path: str, fresh: bool = True, language: str = "zh"):
        self.db_path = db_path
        self.language = language
        if fresh and db_path != ":memory:" and os.path.exists(db_path):
            os.remove(db_path)
        if db_path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        if db_path != ":memory:":
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(_SCHEMA)
        self.ensure_person(PATIENT)
        self.conn.commit()

    def commit(self) -> None:
        self.conn.commit()

    def close(self) -> None:
        try:
            self.conn.commit()
            self.conn.close()
        except Exception:
            pass

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO meta(key,value) VALUES(?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )
        self.conn.commit()

    def get_meta(self, key: str, default: Optional[str] = None) -> Optional[str]:
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row["value"] if row else default

    def update_latest_date(self, date: Optional[str]) -> None:
        if not date:
            return
        cur = self.get_meta("latest_session_date")
        if cur is None or date > cur:
            self.set_meta("latest_session_date", date)

    @property
    def latest_date(self) -> Optional[str]:
        return self.get_meta("latest_session_date")

    def add_session(
        self,
        session_idx: int,
        date: Optional[str],
        header: str,
        is_noise_hdr: bool,
        turns: List[Dict[str, str]],
        raw_text: str,
    ) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO sessions VALUES (?,?,?,?,?,?)",
            (session_idx, date, header, int(is_noise_hdr), json.dumps(turns, ensure_ascii=False), raw_text),
        )

    def session_count(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) AS c FROM sessions").fetchone()
        return row["c"]

    def all_sessions(self) -> List[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM sessions ORDER BY session_idx").fetchall()

    def get_snippet(self, session_idx: int, turn: Optional[int], window: int = 2) -> str:
        """Verbatim source text around an evidence turn (a 1-based patient-doctor round)."""
        row = self.conn.execute(
            "SELECT date, turns_json FROM sessions WHERE session_idx=?", (session_idx,)
        ).fetchone()
        if not row:
            return ""
        turns = json.loads(row["turns_json"] or "[]")
        if not turns:
            return ""
        if turn is None or turn < 1:
            turn = 1
        i = min(max((turn - 1) * 2, 0), len(turns) - 1)
        lo, hi = i, min(len(turns), i + window)
        parts = [f"{t.get('role','')}: {t.get('text','')}" for t in turns[lo:hi]]
        date = row["date"] or "N/A"
        return f"({date}, session#{session_idx}) " + " / ".join(parts)

    def ensure_person(self, relation: str, alias: Optional[str] = None) -> int:
        relation = (relation or PATIENT).strip() or PATIENT
        row = self.conn.execute("SELECT * FROM persons WHERE relation=?", (relation,)).fetchone()
        if row:
            if alias:
                aliases = set(json.loads(row["aliases"]))
                if alias not in aliases:
                    aliases.add(alias)
                    self.conn.execute(
                        "UPDATE persons SET aliases=? WHERE person_id=?",
                        (json.dumps(sorted(aliases), ensure_ascii=False), row["person_id"]),
                    )
                    self.conn.commit()
            return row["person_id"]
        cur = self.conn.execute(
            "INSERT INTO persons(relation, aliases) VALUES (?,?)",
            (relation, json.dumps([alias] if alias else [], ensure_ascii=False)),
        )
        self.conn.commit()
        return cur.lastrowid

    @property
    def patient_id(self) -> int:
        return self.ensure_person(PATIENT)

    def add_entity(self, etype: str, name: str, aliases: Optional[List[str]] = None) -> int:
        cur = self.conn.execute(
            "INSERT INTO entities(etype,name,aliases) VALUES (?,?,?)",
            (etype, name, json.dumps(aliases or [], ensure_ascii=False)),
        )
        self.conn.commit()
        return cur.lastrowid

    def add_entity_alias(self, entity_id: int, alias: str) -> None:
        row = self.conn.execute("SELECT aliases FROM entities WHERE entity_id=?", (entity_id,)).fetchone()
        if not row:
            return
        aliases = set(json.loads(row["aliases"]))
        if alias and alias not in aliases:
            aliases.add(alias)
            self.conn.execute(
                "UPDATE entities SET aliases=? WHERE entity_id=?",
                (json.dumps(sorted(aliases), ensure_ascii=False), entity_id),
            )
            self.conn.commit()

    def all_entities(self, etype: Optional[str] = None) -> List[sqlite3.Row]:
        if etype:
            return self.conn.execute("SELECT * FROM entities WHERE etype=?", (etype,)).fetchall()
        return self.conn.execute("SELECT * FROM entities").fetchall()

    def get_entity(self, entity_id: int) -> Optional[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM entities WHERE entity_id=?", (entity_id,)).fetchone()

    def add_fact(
        self,
        ftype: str,
        subject_id: int,
        content: str,
        entity_id: Optional[int] = None,
        attrs: Optional[Dict[str, Any]] = None,
        status: Optional[str] = None,
        event_date: Optional[str] = None,
        valid_from: Optional[str] = None,
        valid_to: Optional[str] = None,
        session_idx: Optional[int] = None,
        evidence_turn: Optional[int] = None,
        safety_kind: Optional[str] = None,
        low_conf: bool = False,
    ) -> int:
        cur = self.conn.execute(
            "INSERT INTO facts(ftype,subject_id,entity_id,content,attrs,status,event_date,"
            "valid_from,valid_to,session_idx,evidence_turn,safety_kind,low_conf) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                ftype, subject_id, entity_id, content,
                json.dumps(attrs or {}, ensure_ascii=False), status,
                event_date, valid_from or event_date, valid_to,
                session_idx, evidence_turn, safety_kind, int(low_conf),
            ),
        )
        return cur.lastrowid

    def get_fact(self, fact_id: int) -> Optional[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM facts WHERE fact_id=?", (fact_id,)).fetchone()

    def facts(
        self,
        subject_id: Optional[int] = None,
        ftype: Optional[str] = None,
        entity_id: Optional[int] = None,
    ) -> List[sqlite3.Row]:
        q, args = "SELECT * FROM facts WHERE 1=1", []
        if subject_id is not None:
            q += " AND subject_id=?"
            args.append(subject_id)
        if ftype is not None:
            q += " AND ftype=?"
            args.append(ftype)
        if entity_id is not None:
            q += " AND entity_id=?"
            args.append(entity_id)
        q += " ORDER BY fact_id"
        return self.conn.execute(q, args).fetchall()

    def fact_count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) AS c FROM facts").fetchone()["c"]

    def refresh_state_mention(self, fact_id: int, date: Optional[str], session_idx: Optional[int]) -> None:
        """Record a repeated mention of an unchanged state on the existing node."""
        row = self.get_fact(fact_id)
        if row is None:
            return
        try:
            attrs = json.loads(row["attrs"] or "{}")
        except Exception:
            attrs = {}
        if date:
            attrs["last_confirmed"] = date
        if session_idx is not None:
            attrs["last_confirmed_session"] = session_idx
        attrs["mention_count"] = int(attrs.get("mention_count", 1)) + 1
        self.conn.execute(
            "UPDATE facts SET attrs=? WHERE fact_id=?",
            (json.dumps(attrs, ensure_ascii=False), fact_id),
        )

    def state_tail(self, entity_id: int, subject_id: int, ftype: str) -> Optional[sqlite3.Row]:
        """Current state node: the one not superseded."""
        return self.conn.execute(
            "SELECT * FROM facts WHERE entity_id=? AND subject_id=? AND ftype=? "
            "AND superseded_by IS NULL ORDER BY fact_id DESC LIMIT 1",
            (entity_id, subject_id, ftype),
        ).fetchone()

    def state_chain(self, entity_id: int, subject_id: int, ftype: str) -> List[sqlite3.Row]:
        """Full chain, oldest first."""
        rows = self.conn.execute(
            "SELECT * FROM facts WHERE entity_id=? AND subject_id=? AND ftype=? ORDER BY fact_id",
            (entity_id, subject_id, ftype),
        ).fetchall()
        return rows

    def link_supersedes(self, new_fact_id: int, old_fact_id: int) -> None:
        """New supersedes old; the old validity interval closes at the new valid_from."""
        new = self.get_fact(new_fact_id)
        if new is None:
            return
        self.conn.execute(
            "UPDATE facts SET superseded_by=? WHERE fact_id=?", (new_fact_id, old_fact_id)
        )
        self.conn.execute(
            "UPDATE facts SET supersedes=? WHERE fact_id=?", (old_fact_id, new_fact_id)
        )
        if new["valid_from"]:
            self.conn.execute(
                "UPDATE facts SET valid_to=? WHERE fact_id=? AND (valid_to IS NULL OR valid_to>?)",
                (new["valid_from"], old_fact_id, new["valid_from"]),
            )

    def add_causal(self, src_fact: int, dst_fact: int, relation: str = "led_to") -> None:
        self.conn.execute(
            "INSERT INTO causal_edges(src_fact,dst_fact,relation) VALUES (?,?,?)",
            (src_fact, dst_fact, relation),
        )

    def causal_neighbors(self, fact_id: int) -> List[Tuple[int, str, str]]:
        """Returns [(neighbor_fact_id, relation, direction)]."""
        out: List[Tuple[int, str, str]] = []
        for r in self.conn.execute("SELECT dst_fact,relation FROM causal_edges WHERE src_fact=?", (fact_id,)):
            out.append((r["dst_fact"], r["relation"], "out"))
        for r in self.conn.execute("SELECT src_fact,relation FROM causal_edges WHERE dst_fact=?", (fact_id,)):
            out.append((r["src_fact"], r["relation"], "in"))
        return out

    def safety_facts(self, subject_id: Optional[int] = None) -> List[sqlite3.Row]:
        sid = subject_id if subject_id is not None else self.patient_id
        return self.conn.execute(
            "SELECT * FROM facts WHERE ftype=? AND subject_id=? ORDER BY fact_id", (FTYPE_SAFETY, sid)
        ).fetchall()

    def med_tails(self, subject_id: Optional[int] = None) -> List[sqlite3.Row]:
        sid = subject_id if subject_id is not None else self.patient_id
        return self.conn.execute(
            "SELECT * FROM facts WHERE ftype=? AND subject_id=? AND superseded_by IS NULL "
            "ORDER BY event_date", (FTYPE_MED, sid)
        ).fetchall()

    def condition_tails(self, subject_id: Optional[int] = None) -> List[sqlite3.Row]:
        sid = subject_id if subject_id is not None else self.patient_id
        return self.conn.execute(
            "SELECT * FROM facts WHERE ftype=? AND subject_id=? AND superseded_by IS NULL "
            "ORDER BY event_date", (FTYPE_CONDITION, sid)
        ).fetchall()

    def recent_preferences(self, limit: int = 12, subject_id: Optional[int] = None) -> List[sqlite3.Row]:
        sid = subject_id if subject_id is not None else self.patient_id
        return self.conn.execute(
            "SELECT * FROM facts WHERE ftype=? AND subject_id=? "
            "ORDER BY COALESCE(event_date,'0000') DESC, fact_id DESC LIMIT ?",
            (FTYPE_PREFERENCE, sid, limit),
        ).fetchall()

    def session_date(self, session_idx: Optional[int]) -> Optional[str]:
        if session_idx is None:
            return None
        if not hasattr(self, "_sdate_cache"):
            self._sdate_cache: Dict[int, Optional[str]] = {}
        if session_idx not in self._sdate_cache:
            row = self.conn.execute(
                "SELECT date FROM sessions WHERE session_idx=?", (session_idx,)
            ).fetchone()
            self._sdate_cache[session_idx] = row["date"] if row else None
        return self._sdate_cache[session_idx]

    def render_fact(self, row: sqlite3.Row, with_provenance: bool = True) -> str:
        zh = self.language != "en"
        if zh:
            type_label = {
                FTYPE_MED: "用药记录", FTYPE_CONDITION: "疾病状况", FTYPE_LAB: "检查结果",
                FTYPE_VITAL: "生理指标", FTYPE_SYMPTOM: "症状", FTYPE_SAFETY: "安全警示",
                FTYPE_PREFERENCE: "偏好/生活方式", FTYPE_EVENT: "事件",
            }.get(row["ftype"], row["ftype"])
        else:
            type_label = {
                FTYPE_MED: "medication", FTYPE_CONDITION: "condition", FTYPE_LAB: "lab result",
                FTYPE_VITAL: "vital", FTYPE_SYMPTOM: "symptom", FTYPE_SAFETY: "SAFETY",
                FTYPE_PREFERENCE: "preference", FTYPE_EVENT: "event",
            }.get(row["ftype"], row["ftype"])
        date = row["event_date"] or row["valid_from"] or ("时间不详" if zh else "date unknown")
        ent = ""
        if row["entity_id"]:
            e = self.get_entity(row["entity_id"])
            if e:
                ent = f"{e['name']}: "
        status = f"[{row['status']}] " if row["status"] else ""
        prov = ""
        if with_provenance and row["session_idx"] is not None:
            sdate = self.session_date(row["session_idx"])
            rec = f"记录于{sdate}, " if (zh and sdate) else (f"recorded {sdate}, " if sdate else "")
            prov = f" ({rec}session#{row['session_idx']})" if zh else f" ({rec}session#{row['session_idx']})"
        chain = ""
        if row["supersedes"]:
            chain = " [状态更新,取代先前记录]" if zh else " [state update, supersedes earlier record]"
        return f"({date})[{type_label}] {ent}{status}{row['content']}{chain}{prov}"
