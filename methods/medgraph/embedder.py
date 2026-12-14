"""Dense (embedding) and BM25 indexes, and reciprocal rank fusion."""

import hashlib
import math
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:\.[0-9]+)?%?")


def tokenize(text: str) -> List[str]:
    """CJK char-bigrams + ascii words/numbers. Works for zh and en."""
    if not text:
        return []
    text = text.lower()
    tokens = _TOKEN_RE.findall(text)
    cjk = re.sub(r"[^一-鿿]", " ", text)
    for seg in cjk.split():
        if len(seg) == 1:
            tokens.append(seg)
        else:
            tokens.extend(seg[i:i + 2] for i in range(len(seg) - 1))
    return tokens


class HashingEmbedder:
    """Deterministic lexical hashing embedder (offline fallback)."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
                out[i, h % self.dim] += 1.0
            n = np.linalg.norm(out[i])
            if n > 0:
                out[i] /= n
        return out


class OpenAIEmbedder:
    def __init__(
        self,
        model: str = "text-embedding-3-small",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        batch_size: int = 64,
    ):
        from openai import OpenAI

        kwargs = {}
        if api_key:
            kwargs["api_key"] = api_key
        if base_url:
            kwargs["base_url"] = base_url
        self.client = OpenAI(**kwargs)
        self.model = model
        self.batch_size = batch_size

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        import logging
        import time as _time

        vecs: List[List[float]] = []
        clean = [(t or " ")[:6000] for t in texts]
        for i in range(0, len(clean), self.batch_size):
            batch = clean[i:i + self.batch_size]
            last_exc = None
            for attempt in range(4):
                try:
                    resp = self.client.embeddings.create(model=self.model, input=batch)
                    vecs.extend(d.embedding for d in resp.data)
                    last_exc = None
                    break
                except Exception as e:
                    last_exc = e
                    wait = 2 ** attempt
                    logging.getLogger(__name__).warning(
                        f"[medgraph.embedder] embeddings call failed "
                        f"(attempt {attempt + 1}/4, retry in {wait}s): {e}"
                    )
                    _time.sleep(wait)
            if last_exc is not None:
                raise last_exc
        arr = np.asarray(vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms


class LocalEmbedder:
    """Local sentence-transformers embedder (e.g. bge-small-zh-v1.5)."""

    def __init__(self, model: str = "models/bge-small-zh-v1.5", batch_size: int = 64):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model, device="cpu")
        self.batch_size = batch_size

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        clean = [(t or " ") for t in texts]
        arr = self.model.encode(
            clean, batch_size=self.batch_size,
            normalize_embeddings=True, show_progress_bar=False,
        )
        return np.asarray(arr, dtype=np.float32)


def make_embedder(
    provider: str = "openai",
    model: str = "text-embedding-3-small",
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
):
    """Local model for provider 'local'; OpenAI embeddings when a key is available;
    otherwise a lexical hashing embedder."""
    import logging
    import os

    if provider in ("local", "bge", "huggingface"):
        return LocalEmbedder(model=model)

    if provider == "openai":
        key = api_key or os.environ.get("OPENAI_API_KEY", "")
        if key:
            try:
                return OpenAIEmbedder(model=model, api_key=key, base_url=base_url)
            except Exception as e:
                logging.getLogger(__name__).warning(
                    f"[medgraph.embedder] OpenAI embedder init failed ({e}); "
                    "falling back to lexical hashing embedder"
                )
        else:
            logging.getLogger(__name__).warning(
                "[medgraph.embedder] no OPENAI_API_KEY; using lexical hashing "
                "embedder (fine for offline tests, NOT for real evaluation)"
            )
    return HashingEmbedder()


class VectorIndex:
    def __init__(self, embedder):
        self.embedder = embedder
        self.ids: List[int] = []
        self.matrix: Optional[np.ndarray] = None
        self._pending: List[Tuple[int, str]] = []

    def add(self, doc_id: int, text: str) -> None:
        self._pending.append((doc_id, text))

    def _flush(self) -> None:
        if not self._pending:
            return
        texts = [t for _, t in self._pending]
        vecs = self.embedder.embed(texts)
        if self.matrix is None:
            self.matrix = vecs
        else:
            self.matrix = np.vstack([self.matrix, vecs])
        self.ids.extend(i for i, _ in self._pending)
        self._pending = []

    def search(self, query: str, k: int = 10) -> List[Tuple[int, float]]:
        self._flush()
        if self.matrix is None or not self.ids:
            return []
        qv = self.embedder.embed([query])[0]
        sims = self.matrix @ qv
        order = np.argsort(-sims)[:k]
        return [(self.ids[i], float(sims[i])) for i in order]

    def __len__(self) -> int:
        return len(self.ids) + len(self._pending)


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.doc_tokens: Dict[int, Counter] = {}
        self.doc_len: Dict[int, int] = {}
        self.df: Counter = Counter()

    def add(self, doc_id: int, text: str) -> None:
        toks = Counter(tokenize(text))
        self.doc_tokens[doc_id] = toks
        self.doc_len[doc_id] = sum(toks.values())
        for t in toks:
            self.df[t] += 1

    def search(self, query: str, k: int = 10) -> List[Tuple[int, float]]:
        if not self.doc_tokens:
            return []
        n = len(self.doc_tokens)
        avgdl = max(1.0, sum(self.doc_len.values()) / n)
        scores: Dict[int, float] = defaultdict(float)
        for t in set(tokenize(query)):
            df = self.df.get(t, 0)
            if df == 0:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for doc_id, toks in self.doc_tokens.items():
                tf = toks.get(t, 0)
                if tf == 0:
                    continue
                dl = self.doc_len[doc_id]
                scores[doc_id] += idf * tf * (self.k1 + 1) / (
                    tf + self.k1 * (1 - self.b + self.b * dl / avgdl)
                )
        ranked = sorted(scores.items(), key=lambda x: -x[1])[:k]
        return ranked

    def __len__(self) -> int:
        return len(self.doc_tokens)


def rrf_fuse(
    result_lists: Sequence[List[Tuple[int, float]]],
    k: int = 10,
    c: int = 60,
) -> List[Tuple[int, float]]:
    """Reciprocal Rank Fusion across ranked lists of (doc_id, score)."""
    fused: Dict[int, float] = defaultdict(float)
    for results in result_lists:
        for rank, (doc_id, _) in enumerate(results):
            fused[doc_id] += 1.0 / (c + rank + 1)
    ranked = sorted(fused.items(), key=lambda x: -x[1])[:k]
    return ranked


def bigram_overlap(a: str, b: str) -> float:
    """Cheap similarity for entity/option matching (Jaccard over tokens)."""
    ta, tb = set(tokenize(a)), set(tokenize(b))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)
