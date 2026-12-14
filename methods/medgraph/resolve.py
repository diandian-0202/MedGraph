"""Entity and subject resolution. Entities are merged only on a dictionary hit or
high name similarity; otherwise a new entity is created."""

import re
from typing import Optional, Tuple

from methods.medgraph.aliases_zh import ALIAS_TABLES, FAMILY_RELATIONS
from methods.medgraph.embedder import bigram_overlap
from methods.medgraph.store import GraphStore, PATIENT

_MERGE_SIM = 0.75


def normalize_name(name: str) -> str:
    if not name:
        return ""
    name = name.strip().lower()
    name = "".join(
        chr(ord(c) - 0xFEE0) if 0xFF01 <= ord(c) <= 0xFF5E else c for c in name
    )
    name = re.sub(r"[\s　·・、,，。．\.]+", "", name)
    return name


def canonicalize(etype: str, name: str) -> Tuple[str, Optional[str]]:
    """Map a surface name to (canonical, matched_alias) via the seed dictionary."""
    norm = normalize_name(name)
    table = ALIAS_TABLES.get(etype, {})
    for canonical, aliases in table.items():
        if norm == normalize_name(canonical):
            return canonical, None
        for a in aliases:
            if norm == normalize_name(a):
                return canonical, name
    for canonical in table:
        cn = normalize_name(canonical)
        if cn and cn in norm:
            return canonical, name
    return name.strip(), None


def resolve_entity(store: GraphStore, etype: str, surface_name: str) -> Optional[int]:
    """Resolve a surface mention to an entity_id, creating a node if needed."""
    if not surface_name or not surface_name.strip():
        return None
    canonical, alias = canonicalize(etype, surface_name)
    norm_canonical = normalize_name(canonical)

    best_id, best_sim = None, 0.0
    for row in store.all_entities(etype):
        names = [row["name"]]
        try:
            import json
            names += json.loads(row["aliases"] or "[]")
        except Exception:
            pass
        for cand in names:
            if normalize_name(cand) == norm_canonical:
                if alias:
                    store.add_entity_alias(row["entity_id"], alias)
                return row["entity_id"]
            sim = bigram_overlap(canonical, cand)
            if sim > best_sim:
                best_id, best_sim = row["entity_id"], sim

    if best_id is not None and best_sim >= _MERGE_SIM:
        store.add_entity_alias(best_id, canonical)
        if alias:
            store.add_entity_alias(best_id, alias)
        return best_id

    aliases = [surface_name] if alias else []
    return store.add_entity(etype, canonical, aliases)


def resolve_subject(store: GraphStore, subject_raw: str) -> Tuple[Optional[int], bool]:
    """Map a subject label to (person_id, is_patient); person_id is None for
    general knowledge that is not about any person."""
    s = (subject_raw or "").strip()
    low = s.lower()
    if not s or low in ("none", "无", "null"):
        return None, False

    is_family_prefixed = ":" in s or low.startswith("family") or low.startswith("家人")
    rel = s.split(":", 1)[1].strip() if ":" in s else s

    if not is_family_prefixed:
        patient_markers = ("patient", "患者", "本人", "用户", "user", "self")
        if low in patient_markers or any(m in low for m in patient_markers):
            return store.patient_id, True

    for canonical, aliases in FAMILY_RELATIONS.items():
        if rel == canonical or rel in aliases:
            return store.ensure_person(canonical, alias=rel if rel != canonical else None), False
    if low.startswith("family"):
        rel = rel if rel and rel.lower() != "family" else "家人"
        return store.ensure_person(rel), False
    return store.ensure_person(rel or "家人"), False
