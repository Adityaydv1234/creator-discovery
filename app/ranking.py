"""
Multi-signal re-ranker.

Takes a list of candidate creators (output of retrieval) plus a parsed brief
and produces a final ranked list with per-signal score transparency.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Configurable weights — change these without touching ranking logic
# ---------------------------------------------------------------------------

WEIGHTS: dict[str, float] = {
    "semantic":   0.40,
    "niche":      0.25,
    "audience":   0.20,
    "engagement": 0.15,
}

# ---------------------------------------------------------------------------
# Related-niche mapping for soft niche matching
# ---------------------------------------------------------------------------

RELATED_NICHES: dict[str, list[str]] = {
    "skincare":  ["beauty", "wellness", "D2C beauty", "dermatology", "cosmetic"],
    "fitness":   ["health", "gym", "nutrition", "workout", "supplement"],
    "food":      ["cooking", "recipes", "foodie", "restaurant", "snack"],
    "tech":      ["gadgets", "reviews", "unboxing", "software", "devices"],
    "fashion":   ["OOTD", "styling", "streetwear", "luxury fashion", "apparel"],
    "travel":    ["adventure", "vlogging", "travel photography", "backpacking"],
    "finance":   ["investing", "personal finance", "crypto", "budgeting"],
    "parenting": ["mom life", "childcare", "baby products", "family"],
    "gaming":    ["esports", "game reviews", "streaming", "console gaming"],
    "education": ["edtech", "study tips", "career advice", "online learning"],
    "beauty":    ["skincare", "makeup", "cosmetic", "wellness"],
    "wellness":  ["skincare", "fitness", "health", "yoga", "mindfulness"],
}

# ---------------------------------------------------------------------------
# Age-bracket ordering for adjacency checks
# ---------------------------------------------------------------------------

AGE_ORDER = ["13-17", "18-24", "25-34", "35-44", "44+"]

# ---------------------------------------------------------------------------
# Load global engagement stats for normalisation (all 300 creators)
# ---------------------------------------------------------------------------

_global_engagement_min: float = 0.0
_global_engagement_max: float = 30.0  # will be updated on first call


def _load_global_engagement_stats() -> tuple[float, float]:
    data_path = Path(__file__).parent.parent / "data" / "creators.json"
    if not data_path.exists():
        return 0.0, 30.0
    creators: list[dict[str, Any]] = json.loads(data_path.read_text(encoding="utf-8"))
    rates = [c["engagement_rate"] for c in creators]
    return float(min(rates)), float(max(rates))


# Initialise at import time (cheap JSON read)
_global_engagement_min, _global_engagement_max = _load_global_engagement_stats()


# ---------------------------------------------------------------------------
# Signal computations
# ---------------------------------------------------------------------------


def _semantic_score(candidates: list[dict[str, Any]]) -> list[float]:
    """Min-max normalise rrf_scores across the candidate set."""
    rrf = np.array([c.get("rrf_score", 0.0) for c in candidates], dtype=float)
    rng = rrf.max() - rrf.min()
    if rng == 0:
        return [1.0] * len(candidates)
    return ((rrf - rrf.min()) / rng).tolist()


def _niche_score(creator: dict[str, Any], brief_niche: str) -> float:
    """1.0 direct match, 0.5 related, 0.0 none."""
    brief_niche_lower = brief_niche.lower()
    creator_tags_lower = [t.lower() for t in creator.get("niche_tags", [])]

    # Direct match
    if any(brief_niche_lower in tag or tag in brief_niche_lower for tag in creator_tags_lower):
        return 1.0

    # Related match
    related = [r.lower() for r in RELATED_NICHES.get(brief_niche_lower, [])]
    if any(rel in tag or tag in rel for rel in related for tag in creator_tags_lower):
        return 0.5

    return 0.0


def _age_overlap(creator_bracket: str, brief_bracket: str) -> float:
    """
    1.0 if same bracket; 0.5 if adjacent in AGE_ORDER; 0.0 otherwise.
    Handles brief brackets that don't exactly match (e.g. '18-30').
    """
    # Exact match
    if creator_bracket == brief_bracket:
        return 1.0

    # Try adjacency in AGE_ORDER
    try:
        c_idx = AGE_ORDER.index(creator_bracket)
    except ValueError:
        return 0.0

    try:
        b_idx = AGE_ORDER.index(brief_bracket)
        return 0.5 if abs(c_idx - b_idx) == 1 else 0.0
    except ValueError:
        pass

    # brief_bracket is something like "18-30" — check numeric overlap
    m = re.match(r"(\d+)-(\d+)", brief_bracket)
    cm = re.match(r"(\d+)-(\d+)", creator_bracket)
    if m and cm:
        b_lo, b_hi = int(m.group(1)), int(m.group(2))
        c_lo, c_hi = int(cm.group(1)), int(cm.group(2))
        if c_lo <= b_hi and b_lo <= c_hi:  # overlap
            return 1.0
        if abs(c_lo - b_hi) <= 5 or abs(b_lo - c_hi) <= 5:  # adjacent
            return 0.5
    return 0.0


def _gender_match(creator: dict[str, Any], target_gender: str) -> float:
    """
    Parse audience_gender_split (e.g. '70F-30M'), check if dominant gender
    matches the brief's target_gender. Returns 1.0, 0.5, or skipped (None).
    """
    if target_gender == "any":
        return 1.0  # gender doesn't matter, give full score

    split_str = creator.get("audience_gender_split", "50F-50M")
    m = re.match(r"(\d+)F-(\d+)M", split_str, re.IGNORECASE)
    if not m:
        return 0.5  # can't parse

    f_pct = int(m.group(1))
    m_pct = int(m.group(2))
    dominant = "female" if f_pct >= m_pct else "male"

    if dominant == target_gender:
        return 1.0
    # Check if target gender has substantial presence (≥35%)
    target_pct = f_pct if target_gender == "female" else m_pct
    if target_pct >= 35:
        return 0.5
    return 0.0


def _audience_score(creator: dict[str, Any], parsed_brief: dict[str, Any]) -> float:
    """Average of country_match, age_match, gender_match."""
    country_match = (
        1.0
        if creator.get("audience_country", "").lower()
        == parsed_brief.get("target_country", "").lower()
        else 0.3
    )
    age_match = _age_overlap(
        creator.get("audience_age_bracket", ""),
        parsed_brief.get("target_age_bracket", "18-24"),
    )
    gender_match = _gender_match(creator, parsed_brief.get("target_gender", "any"))

    return (country_match + age_match + gender_match) / 3.0


def _engagement_score(creator: dict[str, Any]) -> float:
    """Normalise engagement_rate globally; penalise suspicious creators."""
    eng = creator.get("engagement_rate", 0.0)
    rng = _global_engagement_max - _global_engagement_min
    score = (eng - _global_engagement_min) / rng if rng > 0 else 0.5
    score = max(0.0, min(1.0, score))
    if creator.get("is_suspicious", False):
        score *= 0.3
    return score


# ---------------------------------------------------------------------------
# Public rerank function
# ---------------------------------------------------------------------------


def rerank(
    candidates: list[dict[str, Any]],
    parsed_brief: dict[str, Any],
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """
    Multi-signal re-ranker.

    Args:
        candidates:    Creator dicts with rrf_score attached (from retrieval).
        parsed_brief:  Structured fields from brief_parser.parse_brief().
        top_k:         How many top results to return.

    Returns:
        Sorted list of creator dicts, each enriched with:
            final_score, signal_scores (semantic/niche/audience/engagement)
    """
    if not candidates:
        return []

    brief_niche = parsed_brief.get("niche", "general")

    # Pre-compute semantic scores (needs whole candidate list for normalisation)
    semantic_scores = _semantic_score(candidates)

    ranked: list[dict[str, Any]] = []
    for idx, creator in enumerate(candidates):
        s_semantic  = semantic_scores[idx]
        s_niche     = _niche_score(creator, brief_niche)
        s_audience  = _audience_score(creator, parsed_brief)
        s_engagement = _engagement_score(creator)

        final = (
            WEIGHTS["semantic"]   * s_semantic
            + WEIGHTS["niche"]    * s_niche
            + WEIGHTS["audience"] * s_audience
            + WEIGHTS["engagement"] * s_engagement
        )

        enriched = dict(creator)
        enriched["final_score"] = round(final, 4)
        enriched["signal_scores"] = {
            "semantic":   round(s_semantic, 4),
            "niche":      round(s_niche, 4),
            "audience":   round(s_audience, 4),
            "engagement": round(s_engagement, 4),
        }
        ranked.append(enriched)

    ranked.sort(key=lambda c: c["final_score"], reverse=True)
    return ranked[:top_k]
