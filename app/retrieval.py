"""
Hybrid retrieval: BM25 (rank_bm25) + Dense (sentence-transformers all-MiniLM-L6-v2)
fused with Reciprocal Rank Fusion (RRF).

Usage:
    from app.retrieval import build_indexes, retrieve

    build_indexes(creators)          # call once at startup
    results = retrieve("skincare India UGC", top_k=50)
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Module-level state (populated by build_indexes)
# ---------------------------------------------------------------------------

_creators: list[dict[str, Any]] = []
_id_to_creator: dict[str, dict[str, Any]] = {}
_bm25: BM25Okapi | None = None
_dense_model: SentenceTransformer | None = None
_dense_embeddings: np.ndarray | None = None  # shape (N, dim)
_creator_ids: list[str] = []

RRF_K: int = 60


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------


def _creator_to_text(creator: dict[str, Any]) -> str:
    """Concatenate all searchable fields into one string."""
    parts = [
        creator.get("bio", ""),
        " ".join(creator.get("niche_tags", [])),
        " ".join(creator.get("sample_titles", [])),
        creator.get("content_style", ""),
        creator.get("platform", ""),
        creator.get("audience_country", ""),
    ]
    return " ".join(parts)


def _tokenize(text: str) -> list[str]:
    """Lowercase, split on non-alphanumeric characters."""
    return re.sub(r"[^a-zA-Z0-9\s]", " ", text.lower()).split()


# ---------------------------------------------------------------------------
# Index construction
# ---------------------------------------------------------------------------


def build_indexes(creators: list[dict[str, Any]]) -> None:
    """
    Build BM25 and dense indexes from the creator list.
    Must be called once at startup before any calls to retrieve().
    """
    global _creators, _id_to_creator, _bm25, _dense_model, _dense_embeddings, _creator_ids

    _creators = creators
    _creator_ids = [c["id"] for c in creators]
    _id_to_creator = {c["id"]: c for c in creators}

    corpus_texts = [_creator_to_text(c) for c in creators]

    # BM25
    tokenized_corpus = [_tokenize(t) for t in corpus_texts]
    _bm25 = BM25Okapi(tokenized_corpus)

    # Dense
    print("Loading sentence-transformer model (all-MiniLM-L6-v2)…")
    _dense_model = SentenceTransformer("all-MiniLM-L6-v2")
    print("Encoding creator corpus…")
    _dense_embeddings = _dense_model.encode(
        corpus_texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True
    )
    print(f"Indexes built. {len(_creators)} creators indexed.")


# ---------------------------------------------------------------------------
# RRF fusion
# ---------------------------------------------------------------------------


def _rrf_fusion(
    bm25_ranked: list[tuple[str, int]],
    dense_ranked: list[tuple[str, int]],
    k: int = RRF_K,
) -> dict[str, float]:
    """
    Reciprocal Rank Fusion.

    Args:
        bm25_ranked:  list of (creator_id, 1-based rank) from BM25
        dense_ranked: list of (creator_id, 1-based rank) from dense retrieval
        k:            RRF constant (default 60)

    Returns:
        dict mapping creator_id -> rrf_score (higher is better)
    """
    scores: dict[str, float] = {}
    for creator_id, rank in bm25_ranked:
        scores[creator_id] = scores.get(creator_id, 0.0) + 1.0 / (k + rank)
    for creator_id, rank in dense_ranked:
        scores[creator_id] = scores.get(creator_id, 0.0) + 1.0 / (k + rank)
    return scores


# ---------------------------------------------------------------------------
# Public retrieve function
# ---------------------------------------------------------------------------


def retrieve(query: str, top_k: int = 50) -> list[dict[str, Any]]:
    """
    Hybrid retrieval pipeline:
      1. BM25 top-50
      2. Dense cosine-similarity top-50
      3. RRF fusion
      4. Return top_k enriched creator dicts with rrf_score attached

    Args:
        query:  Free-text query (from brief or parsed niche/description)
        top_k:  Number of results to return after fusion

    Returns:
        List of creator dicts sorted by rrf_score descending,
        each with an extra key "rrf_score".
    """
    if _bm25 is None or _dense_model is None or _dense_embeddings is None:
        raise RuntimeError("Indexes not built. Call build_indexes() first.")

    fetch_n = min(50, len(_creators))

    # --- BM25 ---
    tokens = _tokenize(query)
    bm25_scores_arr = _bm25.get_scores(tokens)
    bm25_top_indices = np.argsort(bm25_scores_arr)[::-1][:fetch_n]
    bm25_ranked = [(_creator_ids[idx], rank + 1) for rank, idx in enumerate(bm25_top_indices)]

    # --- Dense ---
    query_emb = _dense_model.encode([query], normalize_embeddings=True)  # (1, dim)
    cosine_sims = (_dense_embeddings @ query_emb.T).squeeze()            # (N,)
    dense_top_indices = np.argsort(cosine_sims)[::-1][:fetch_n]
    dense_ranked = [(_creator_ids[idx], rank + 1) for rank, idx in enumerate(dense_top_indices)]

    # --- RRF ---
    rrf_scores = _rrf_fusion(bm25_ranked, dense_ranked)

    # --- Sort and return top_k ---
    sorted_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]
    results: list[dict[str, Any]] = []
    for cid in sorted_ids:
        creator = dict(_id_to_creator[cid])  # shallow copy
        creator["rrf_score"] = rrf_scores[cid]
        results.append(creator)

    return results
