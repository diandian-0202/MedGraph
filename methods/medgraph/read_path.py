"""Read path: chain-level retrieval with evidence packs.

  1. question parsing   patient scope and an explicit target date
  2. chain retrieval    BM25 and dense ranking of facts, mapped to units, fused with RRF
  3. evidence packs     per unit at most 3 lines: matched fact, state at the date, previous record
  4. causal expansion   causal neighbours of the matched facts, patient only
  5. date range         records on the date(s) named in the question
"""

import json
import re
from typing import Dict, List, Optional, Sequence, Tuple

from methods.medgraph.embedder import rrf_fuse
from methods.medgraph.store import (
    FTYPE_CONDITION, FTYPE_MED, FTYPE_LAB, FTYPE_VITAL,
)

STATEFUL = (FTYPE_MED, FTYPE_CONDITION, FTYPE_LAB, FTYPE_VITAL)
MEASURED = (FTYPE_LAB, FTYPE_VITAL)

SCAN_FACTS = 256
SCAN_UNITS = 32
TOP_UNITS = 8
CAUSAL_CAP = 4
RANGE_FACT_CAP = 12
RANGE_STATE_CAP = 4
SNIPPET_K = 3

_DATE_RE = re.compile(r"(20\d{2})\s*[-/年.]\s*(\d{1,2})\s*[-/月.]\s*(\d{1,2})")


def target_date(question: str) -> Optional[str]:
    m = _DATE_RE.search(question or "")
    if not m:
        return None
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not (1 <= mo <= 12 and 1 <= d <= 31):
        return None
    return f"{y:04d}-{mo:02d}-{d:02d}"


def unit_key(row) -> Tuple:
    if row["ftype"] in STATEFUL and row["entity_id"] is not None:
        return ("chain", row["entity_id"], row["subject_id"], row["ftype"])
    return ("fact", row["fact_id"])


def _subject_ok(r, sid, pid) -> bool:
    return sid == pid or not r.subject_isolation


def _route_units(r, ranked: Sequence[Tuple[int, float]], patient_id: int):
    keys: List[Tuple] = []
    hits: Dict[Tuple, List[Tuple[int, float]]] = {}
    seen: Dict[Tuple, int] = {}
    scanned = 0
    for fid, score in ranked:
        if not _subject_ok(r, r._fact_subject.get(fid), patient_id):
            continue
        row = r.store.get_fact(fid)
        if row is None:
            continue
        scanned += 1
        k = unit_key(row)
        hits.setdefault(k, []).append((fid, score))
        if k not in seen:
            seen[k] = len(keys)
            keys.append(k)
        if scanned >= SCAN_FACTS or len(keys) >= SCAN_UNITS:
            break
    return keys, hits


def retrieve_units(r, query: str, want: int = TOP_UNITS):
    pid = r.store.patient_id
    dense = r.fact_vec.search(query, SCAN_FACTS)
    lex = r.fact_bm25.search(query, SCAN_FACTS)

    route_keys = []
    all_hits: Dict[Tuple, Dict[int, float]] = {}
    for ranked in (dense, lex):
        keys, hits = _route_units(r, ranked, pid)
        route_keys.append(keys)
        for k, hl in hits.items():
            d = all_hits.setdefault(k, {})
            for fid, s in hl:
                d[fid] = d.get(fid, 0.0) + s

    index: Dict[Tuple, int] = {}
    rev: List[Tuple] = []
    lists = []
    for keys in route_keys:
        lst = []
        for k in keys:
            if k not in index:
                index[k] = len(rev); rev.append(k)
            lst.append((index[k], 0.0))
        lists.append(lst)
    fused = rrf_fuse(lists, k=max(want, 1), c=60)
    fused.sort(key=lambda x: (-x[1], str(rev[x[0]])))
    return [(rev[i], sc, all_hits.get(rev[i], {})) for i, sc in fused[:want]]


def _anchor(r, key: Tuple, tdate: Optional[str]):
    """State at the target date: for medications and conditions, the record whose
    validity interval covers the date (else the current record); for labs and
    vitals, the latest measurement up to the date."""
    if key[0] != "chain":
        return None, ""
    _, eid, sid, ftype = key
    chain = r.store.state_chain(eid, sid, ftype)
    if not chain:
        return None, ""
    if ftype in MEASURED:
        dated = [c for c in chain if c["event_date"]]
        if not dated:
            return None, ""
        upto = [c for c in dated if c["event_date"] <= tdate] if tdate else dated
        if upto:
            row = max(upto, key=lambda c: (c["event_date"], c["fact_id"]))
            return row, (f"最近测量(截至{tdate})" if tdate else "最近测量")
        row = min(dated, key=lambda c: (c["event_date"], c["fact_id"]))
        return row, "最早测量"
    if tdate:
        for c in chain:
            vf, vt = c["valid_from"], c["valid_to"]
            if vf and vf <= tdate and (vt is None or vt > tdate):
                return c, f"截至{tdate}的状态"
    tail = [c for c in chain if c["superseded_by"] is None]
    row = tail[-1] if tail else chain[-1]
    return row, "当前状态"


def _relation(r, matched, anchor, shown: set):
    """The record the anchor replaced, else a causal neighbour of the matched fact."""
    if anchor is not None and anchor["supersedes"]:
        prev = r.store.get_fact(anchor["supersedes"])
        if prev is not None and prev["fact_id"] not in shown:
            delta = ""
            try:
                attrs = json.loads(anchor["attrs"] or "{}")
                if attrs.get("replaces"):
                    delta = f"(由 {attrs['replaces']} 改为当前值)"
            except Exception:
                pass
            return prev, "上一次记录" + delta
    if matched is not None:
        for nid, rel, direction in r.store.causal_neighbors(matched["fact_id"]):
            if nid in shown:
                continue
            row = r.store.get_fact(nid)
            if row is None or not _subject_ok(r, row["subject_id"], r.store.patient_id):
                continue
            return row, ("→ 导致" if direction == "out" else "← 由此导致")
    return None, ""


def build_pack(r, key, hits: Dict[int, float], tdate: Optional[str], shown: set):
    lines: List[str] = []
    ids: List[int] = []
    matched = None
    if hits:
        best = max(hits.items(), key=lambda kv: (kv[1], -kv[0]))[0]
        matched = r.store.get_fact(best)
    if matched is not None and matched["fact_id"] not in shown:
        lines.append("  [命中] " + r.render(matched))
        ids.append(matched["fact_id"]); shown.add(matched["fact_id"])

    anchor, alabel = _anchor(r, key, tdate)
    if anchor is not None and anchor["fact_id"] not in shown:
        lines.append(f"  [{alabel}] " + r.render(anchor))
        ids.append(anchor["fact_id"]); shown.add(anchor["fact_id"])
    elif (lines and anchor is not None and matched is not None
          and anchor["fact_id"] == matched["fact_id"] and alabel):
        lines[0] = lines[0].replace("[命中]", f"[命中·{alabel}]", 1)

    rel, rlabel = _relation(r, matched, anchor if anchor is not None else matched, shown)
    if rel is not None:
        lines.append(f"  [{rlabel}] " + r.render(rel))
        ids.append(rel["fact_id"]); shown.add(rel["fact_id"])
    return lines, ids


def query_dates(question: str) -> List[str]:
    out: List[str] = []
    for y, m, d in _DATE_RE.findall(question or ""):
        try:
            key = f"{int(y):04d}-{int(m):02d}-{int(d):02d}"
        except ValueError:
            continue
        if key not in out:
            out.append(key)
    return out


def range_block(r, question: str, shown: set) -> List[str]:
    """Records inside the window of the date(s) named in the question, and the
    medication and condition states in force when the window opens."""
    dates = query_dates(question)
    if not dates:
        return []
    lo, hi = dates[0], dates[-1]
    if hi < lo:
        lo, hi = hi, lo
    pid = r.store.patient_id
    any_subject = 0 if r.subject_isolation else 1

    rows = r.store.conn.execute(
        """SELECT DISTINCT f.fact_id,
                  COALESCE(substr(f.event_date,1,10), substr(s.date,1,10)) AS d
             FROM facts f LEFT JOIN sessions s ON s.session_idx = f.session_idx
            WHERE (f.subject_id = ? OR ?)
              AND ( substr(COALESCE(s.date,''),1,10)       BETWEEN ? AND ?
                 OR substr(COALESCE(f.event_date,''),1,10) BETWEEN ? AND ? )
            ORDER BY d, f.fact_id""",
        (pid, any_subject, lo, hi, lo, hi),
    ).fetchall()

    lines: List[str] = []
    for row in rows:
        fid = row["fact_id"]
        if fid in shown:
            continue
        fact = r.store.get_fact(fid)
        if fact is None:
            continue
        lines.append("  " + r.render(fact))
        shown.add(fid)
        if len(lines) >= RANGE_FACT_CAP:
            break

    state_lines: List[str] = []
    srows = r.store.conn.execute(
        """SELECT * FROM facts
            WHERE (subject_id = ? OR ?) AND ftype IN (?, ?)
              AND valid_from IS NOT NULL AND valid_from < ?
              AND (valid_to IS NULL OR valid_to > ?)
            ORDER BY fact_id DESC""",
        (pid, any_subject, FTYPE_MED, FTYPE_CONDITION, lo, lo),
    ).fetchall()
    for fact in srows:
        if fact["fact_id"] in shown:
            continue
        state_lines.append("  " + r.render(fact))
        shown.add(fact["fact_id"])
        if len(state_lines) >= RANGE_STATE_CAP:
            break

    out: List[str] = []
    if lines:
        label = (f"--- 题面日期 {lo} 的记录 ---" if lo == hi
                 else f"--- 题面区间 {lo} ~ {hi} 内的记录 ---")
        out.append(label); out.extend(lines)
    if state_lines:
        out.append(f"--- {lo} 当时仍然有效的用药/诊断状态 ---")
        out.extend(state_lines)
    return out


def read(r, query: str) -> Tuple[List[str], List[str]]:
    """Returns (fact_lines, source_snippets) for one question."""
    tdate = target_date(query)
    units = retrieve_units(r, query, want=TOP_UNITS)

    shown: set = set()
    lines: List[str] = []
    matched_ids: List[int] = []
    for key, score, hits in units:
        if hits:
            matched_ids.append(max(hits.items(), key=lambda kv: (kv[1], -kv[0]))[0])
        head = r.unit_label(key)
        pack, ids = build_pack(r, key, hits, tdate, shown)
        if not pack:
            continue
        lines.append(head)
        lines.extend(pack)

    causal: List[int] = []
    pid = r.store.patient_id
    for fid in matched_ids:
        for nid, rel, direction in r.store.causal_neighbors(fid):
            if nid in shown or nid in causal:
                continue
            row = r.store.get_fact(nid)
            if row is None or not _subject_ok(r, row["subject_id"], pid):
                continue
            causal.append(nid)
            if len(causal) >= CAUSAL_CAP:
                break
        if len(causal) >= CAUSAL_CAP:
            break
    if causal:
        lines.append("--- 图上关联事实(因果) ---")
        for nid in causal:
            row = r.store.get_fact(nid)
            if row is not None:
                lines.append("  " + r.render(row))
        shown.update(causal)

    lines.extend(range_block(r, query, shown))

    snippets: List[str] = []
    for fid in matched_ids[:SNIPPET_K]:
        row = r.store.get_fact(fid)
        if row is not None and row["session_idx"] is not None:
            snip = r.store.get_snippet(row["session_idx"], row["evidence_turn"])
            if snip:
                snippets.append(snip)
    return lines, snippets
