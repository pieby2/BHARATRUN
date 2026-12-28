"""Hybrid retrieval: Indic-safe BM25 + optional BGE-M3 dense + RRF + amendment expansion.

Design choices:
- Pure-Python BM25 keeps Devanagari/Indic combining marks (matras) intact!
- Dense embeddings use sentence-transformers ('BAAI/bge-m3') when installed and enabled;
  gracefully degrades to character n-gram TF-IDF cosine on CPU-only/offline setups.
- Reciprocal Rank Fusion (RRF) merges lexical + semantic rankings robustly.
- Amendment expansion pulls superseding/superseded circular pages into the same context
  window so the verifier never answers from a stale clause silently!
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import numpy as np

from .config import SandarbhConfig
from .schemas import Chunk, PageArtifact, RetrievedItem

# Preserves ASCII alnum + hyphen/slash ref IDs + full Indic Unicode ranges including combining marks.
_TOKEN_RE = re.compile(
    r"[A-Za-z0-9]+(?:[-/][A-Za-z0-9]+)*|[\u0900-\u0D7F\u0900-\u097F]+",
    re.UNICODE,
)
_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "what", "which", "who", "when", "where", "how", "does", "did", "can", "will",
    "shall", "is", "in", "on", "at", "of", "to", "by", "as", "an", "a", "or", "be",
    "under", "about", "into", "per", "any", "all", "its", "their", "have", "has",
}


def tokenize_indic_safe(text: str) -> list[str]:
    """Tokenize English, reference IDs (e.g. SYN-DL-2026/11), and Indic scripts safely."""
    raw = _TOKEN_RE.findall(text.lower())
    tokens: list[str] = []
    for tok in raw:
        if tok in _STOPWORDS or len(tok) < 2:
            continue
        tokens.append(tok)
        # Also index sub-parts of slash/hyphen reference codes for partial queries.
        if "-" in tok or "/" in tok:
            for part in re.split(r"[-/]", tok):
                if len(part) >= 2 and part not in _STOPWORDS:
                    tokens.append(part)
    return tokens


class IndicBM25:
    """Pure-Python Okapi BM25 index."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize_indic_safe(t) for t in texts]
        self.doc_lens = [len(d) for d in self.doc_tokens]
        self.avg_dl = (sum(self.doc_lens) / len(self.doc_lens)) if self.doc_lens else 1.0
        self.n_docs = len(self.doc_tokens)
        self.tf: list[Counter[str]] = [Counter(d) for d in self.doc_tokens]
        df: Counter[str] = Counter()
        for counts in self.tf:
            for term in counts:
                df[term] += 1
        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def scores(self, query: str) -> list[float]:
        q_tokens = tokenize_indic_safe(query)
        out = [0.0] * self.n_docs
        if not q_tokens or self.n_docs == 0:
            return out
        for i in range(self.n_docs):
            dl = self.doc_lens[i] or 1
            counts = self.tf[i]
            score = 0.0
            for t in q_tokens:
                tf = counts.get(t, 0)
                if tf == 0:
                    continue
                idf = self.idf.get(t, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                score += idf * ((tf * (self.k1 + 1.0)) / denom)
            out[i] = score
        return out


class CharNgramDenseFallback:
    """Lightweight deterministic vector fallback (zero external download)."""

    def __init__(self, texts: list[str], n: int = 4):
        self.n = n
        self.vocab: dict[str, int] = {}
        doc_counters: list[Counter[str]] = []
        df: Counter[str] = Counter()
        for txt in texts:
            c = self._char_counts(txt)
            doc_counters.append(c)
            for g in c:
                df[g] += 1
        # Cap vocab to keep memory tiny.
        top_terms = [g for g, _ in df.most_common(12000)]
        self.vocab = {g: idx for idx, g in enumerate(top_terms)}
        n_docs = max(1, len(texts))
        self.idf = np.array(
            [math.log((n_docs + 1.0) / (df[g] + 1.0)) + 1.0 for g in top_terms],
            dtype=np.float32,
        )
        mat = np.zeros((len(texts), len(top_terms)), dtype=np.float32)
        for row, c in enumerate(doc_counters):
            for g, cnt in c.items():
                col = self.vocab.get(g)
                if col is not None:
                    mat[row, col] = (1.0 + math.log(cnt)) * self.idf[col]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.mat = mat / norms

    def _char_counts(self, text: str) -> Counter[str]:
        norm = re.sub(r"\s+", " ", text.lower()).strip()
        if len(norm) < self.n:
            return Counter([norm]) if norm else Counter()
        return Counter(norm[i : i + self.n] for i in range(len(norm) - self.n + 1))

    def scores(self, query: str) -> list[float]:
        if self.mat.shape[1] == 0:
            return [0.0] * self.mat.shape[0]
        q_vec = np.zeros(self.mat.shape[1], dtype=np.float32)
        for g, cnt in self._char_counts(query).items():
            col = self.vocab.get(g)
            if col is not None:
                q_vec[col] = (1.0 + math.log(cnt)) * self.idf[col]
        norm = float(np.linalg.norm(q_vec))
        if norm == 0.0:
            return [0.0] * self.mat.shape[0]
        q_vec /= norm
        sims = self.mat @ q_vec
        return sims.tolist()


class DenseEncoderIndex:
    """Multilingual dense retriever via sentence-transformers (e.g. BAAI/bge-m3)."""

    def __init__(self, model_id: str, texts: list[str], use_fallback: bool = False):
        self.model_id = model_id
        self.backend_name = "char_ngram_fallback"
        self._model: Any = None
        self._mat: np.ndarray | None = None
        self._fallback: CharNgramDenseFallback | None = None

        if use_fallback:
            self._fallback = CharNgramDenseFallback(texts)
            return

        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            # Keep dense encoder on CPU so it never steals T4 VRAM from Patram 1.5-7B
            # (encoding <500 document chunks on CPU takes only a couple of seconds).
            self._model = SentenceTransformer(model_id, device="cpu")
            embs = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            self._mat = np.asarray(embs, dtype=np.float32)
            self.backend_name = model_id
        except Exception:
            self._fallback = CharNgramDenseFallback(texts)
            self.backend_name = "char_ngram_fallback"

    def scores(self, query: str) -> list[float]:
        if self._fallback is not None:
            return self._fallback.scores(query)
        q_emb = np.asarray(
            self._model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0],
            dtype=np.float32,
        )
        return (self._mat @ q_emb).tolist()


def route_query(query):
    """Use exact code or equipment size matches before semantic similarity."""
    if re.search(r"\b[a-z0-9]+(?:[-/][a-z0-9]+){2,}\b|\b\d+(?:\.\d+)?\s*hp\b", query, re.I):
        return "bm25"
    return "hybrid"


def route_v2(query):
    if re.search(r"amend|supersed|corrigendum|revis|conflict|संशोधन", query, re.I):
        return "hybrid"
    if route_query(query) == "bm25":
        return "bm25"
    if re.search(r"[\u0900-\u097f]", query):
        return "dense"
    return "hybrid"


class HybridRetriever:
    """BM25 + Multilingual Dense + RRF + Amendment/Supersession graph expansion."""

    def __init__(
        self,
        chunks: list[Chunk],
        pages: list[PageArtifact],
        config: SandarbhConfig,
        mode: str = "hybrid",
        force_dense_fallback: bool = False,
    ):
        self.chunks = chunks
        self.pages = pages
        self.page_map = {p.page_id: p for p in pages}
        self.config = config
        self.mode = mode  # "bm25", "dense", or "hybrid"
        texts = [c.text for c in chunks]
        self.bm25 = IndicBM25(texts)
        self.dense: DenseEncoderIndex | None = None
        if mode in {"dense", "hybrid", "adaptive"} and config.enable_dense:
            # Evaluation owns this cache, so uploaded UI documents never cross sessions.
            cache = getattr(config, "_eval_indexes", None)
            key = (config.embedding_model_id, tuple(texts), force_dense_fallback)
            if cache is not None and key in cache:
                self.dense = cache[key]
            else:
                self.dense = DenseEncoderIndex(config.embedding_model_id, texts, use_fallback=force_dense_fallback)
                if cache is not None:
                    cache.clear()
                    cache[key] = self.dense
        # Pre-compute ref_no -> page_ids and supersedes edges for amendment linking.
        self.ref_to_pages: dict[str, set[str]] = {}
        self.supersedes_edges: dict[str, set[str]] = {}
        for p in pages:
            ref = p.metadata.ref_no.strip().lower()
            sup = p.metadata.supersedes_ref.strip().lower()
            if ref:
                self.ref_to_pages.setdefault(ref, set()).add(p.page_id)
        for p in pages:
            ref = p.metadata.ref_no.strip().lower()
            sup = p.metadata.supersedes_ref.strip().lower()
            if sup:
                targets = self.ref_to_pages.get(sup, set())
                for target_pid in targets:
                    self.supersedes_edges.setdefault(target_pid, set()).add(p.page_id)
                    self.supersedes_edges.setdefault(p.page_id, set()).add(target_pid)
                # Also match substring ref mentions inside doc text for robustness.
                for other in pages:
                    if other.page_id == p.page_id:
                        continue
                    if sup in other.markdown.lower() or (ref and ref in other.markdown.lower()):
                        self.supersedes_edges.setdefault(other.page_id, set()).add(p.page_id)
                        self.supersedes_edges.setdefault(p.page_id, set()).add(other.page_id)

        self._reranker: Any = None
        if config.enable_reranker and not force_dense_fallback:
            self._init_reranker()

    def _init_reranker(self) -> None:
        try:
            from sentence_transformers import CrossEncoder  # type: ignore

            # Pin cross-encoder reranker to CPU so it never steals T4 VRAM from Patram 1.5-7B.
            self._reranker = CrossEncoder(self.config.reranker_model_id, device="cpu")
        except Exception:
            self._reranker = None

    @staticmethod
    def _ranks(scores: list[float]) -> dict[int, int]:
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return {idx: rank + 1 for rank, idx in enumerate(order)}

    def retrieve(
        self,
        query: str,
        top_k_pages: int | None = None,
        enable_amendment_expansion: bool | None = None,
    ) -> list[RetrievedItem]:
        """Return ranked unique document pages with fusion signal transparency."""
        if not self.chunks:
            return []
        mode = route_query(query) if self.mode == "adaptive" else self.mode
        if self.mode == "adaptive_v2":
            mode = route_v2(query)
            if mode == "dense" and (self.dense is None or self.dense.backend_name == "char_ngram_fallback"):
                mode = "hybrid"
        k_pages = top_k_pages or self.config.top_k_pages
        do_expand = (
            self.config.enable_amendment_expansion
            if enable_amendment_expansion is None
            else enable_amendment_expansion
        )
        rrf_k = self.config.rrf_k
        q_lower = query.lower()

        bm25_scores = self.bm25.scores(query)
        dense_scores = self.dense.scores(query) if mode != "bm25" and self.dense is not None else [0.0] * len(self.chunks)

        bm25_ranks = self._ranks(bm25_scores)
        dense_ranks = self._ranks(dense_scores)

        fused: list[tuple[int, float, dict[str, float]]] = []
        for idx, ch in enumerate(self.chunks):
            score = 0.0
            signals: dict[str, float] = {
                "bm25": round(bm25_scores[idx], 4),
                "dense": round(dense_scores[idx], 4),
            }
            if self.mode in {"adaptive", "adaptive_v2"}:
                signals["route_" + mode] = 1.0
            if mode == "bm25":
                score = bm25_scores[idx]
            elif mode == "dense":
                score = dense_scores[idx]
            else:
                if bm25_scores[idx] > 0:
                    score += self.config.bm25_weight / (rrf_k + bm25_ranks[idx])
                if dense_scores[idx] > 0:
                    score += self.config.dense_weight / (rrf_k + dense_ranks[idx])
                # Keep metadata chunks as supportive routing signals, not noise drowning body matches.
                if ch.chunk_type == "metadata":
                    score *= 0.72
                # Exact ref_no / metadata boost for Indian circulars & tenders.
                if ch.ref_no and ch.ref_no.lower() in q_lower:
                    boost = self.config.metadata_boost / rrf_k
                    score += boost
                    signals["ref_boost"] = round(boost, 5)
                if ch.chunk_type == "table" and any(
                    kw in q_lower for kw in ("table", "rate", "fee", "emd", "amount", "rs", "₹", "percent", "%", "limit", "threshold")
                ):
                    t_boost = 0.15 / rrf_k
                    score += t_boost
                    signals["table_boost"] = round(t_boost, 5)
            if (mode == "bm25" and bm25_scores[idx] <= 0
                    or mode == "dense" and dense_scores[idx] <= 0
                    or mode == "hybrid" and max(bm25_scores[idx], dense_scores[idx]) <= 0):
                continue
            if self.mode == "adaptive_v2" and ch.chunk_type == "table" and re.search(
                    r"quantity|cost|price|amount|fee|rate|qty|emd|मात्रा|कीमत", q_lower):
                from .evidence import rows
                if any(re.search(r"(?<![\w.])"+re.escape(v[0].lower())+r"(?!\w)", q_lower)
                       for _,v,_ in rows(ch.text) if len(v[0]) >= 4):
                    score *= 1.5
                    signals["row_match"] = 1.0
            fused.append((idx, score, signals))

        if self.mode in {"adaptive", "adaptive_v2"} and mode == "bm25" and not fused:
            from copy import copy
            fallback = copy(self)
            fallback.mode = "hybrid"
            hits = fallback.retrieve(query, k_pages, do_expand)
            for hit in hits:
                hit.signals["route_hybrid"] = 1.0
            return hits
        fused.sort(key=lambda x: x[1], reverse=True)
        top_chunks = fused[: max(self.config.top_k_chunks, k_pages * 2)]

        # Optional cross-encoder rerank over top candidate chunks.
        if self._reranker is not None and top_chunks:
            pairs = [(query, self.chunks[i].text[:1200]) for i, _, _ in top_chunks]
            rerank_scores = list(self._reranker.predict(pairs))
            top_chunks = [
                (i, float(rs), {**sig, "rerank": round(float(rs), 4)})
                for (i, _, sig), rs in zip(top_chunks, rerank_scores)
            ]
            top_chunks.sort(key=lambda x: x[1], reverse=True)

        # Collapse chunk scores to unique pages (max + small secondary-chunk bonus).
        page_best: dict[str, RetrievedItem] = {}
        for idx, score, sig in top_chunks:
            ch = self.chunks[idx]
            if ch.page_id not in page_best:
                page_best[ch.page_id] = RetrievedItem(
                    page_id=ch.page_id,
                    doc_id=ch.doc_id,
                    page_no=ch.page_no,
                    score=round(score, 6),
                    chunk_id=ch.chunk_id,
                    chunk_type=ch.chunk_type,
                    snippet=ch.text[:550],
                    image_path=ch.image_path,
                    signals=sig,
                )
            else:
                # Reward pages hit by multiple distinct atomic chunks (e.g., header + table).
                page_best[ch.page_id].score = round(page_best[ch.page_id].score + 0.08 * max(0.0, score), 6)

        ranked_pages = sorted(page_best.values(), key=lambda x: x.score, reverse=True)

        # Amendment / Corrigendum expansion: if we hit an original page, pull its linked update!
        if do_expand and ranked_pages:
            selected = ranked_pages[:k_pages]
            present = {item.page_id for item in selected}
            expanded: list[RetrievedItem] = list(selected)
            for item in selected[:2]:
                for linked_pid in sorted(self.supersedes_edges.get(item.page_id, set())):
                    if linked_pid in present:
                        continue
                    lp = self.page_map.get(linked_pid)
                    if lp is None:
                        continue
                    present.add(linked_pid)
                    expanded.append(
                        RetrievedItem(
                            page_id=lp.page_id,
                            doc_id=lp.doc_id,
                            page_no=lp.page_no,
                            score=round(item.score * 0.92, 6),
                            chunk_id=f"{lp.page_id}#amend_link",
                            chunk_type="metadata",
                            snippet=(lp.markdown or "")[:550],
                            image_path=lp.image_path,
                            signals={"amendment_link": 1.0},
                        )
                    )
                    if len(expanded) >= k_pages + 1:
                        break
                if len(expanded) >= k_pages + 1:
                    break
            return expanded

        return ranked_pages[:k_pages]
