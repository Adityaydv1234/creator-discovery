"""
Campaign brief parser.

Primary:  Calls Anthropic Claude to extract structured fields from raw brief text.
Fallback: Simple keyword matching if API key is missing or the call fails.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default / fallback values
# ---------------------------------------------------------------------------

_DEFAULTS: dict[str, Any] = {
    "niche": "general",
    "target_country": "India",
    "target_age_bracket": "18-24",
    "target_gender": "any",
    "budget_tier": "micro",
    "platform_preference": "any",
    "content_style": "UGC reviews",
}

# ---------------------------------------------------------------------------
# Keyword-based fallback extractor
# ---------------------------------------------------------------------------


def _keyword_extract(brief: str) -> dict[str, Any]:
    """Heuristic extraction when LLM is unavailable."""
    text = brief.lower()
    result: dict[str, Any] = dict(_DEFAULTS)

    # niche
    niche_keywords = {
        "skincare": ["skincare", "skin care", "serum", "moisturiser", "moisturizer", "sunscreen"],
        "fitness": ["fitness", "gym", "workout", "protein", "supplement", "health"],
        "food": ["food", "recipe", "restaurant", "delivery", "cooking", "snack"],
        "tech": ["tech", "gadget", "software", "app", "laptop", "phone", "device"],
        "fashion": ["fashion", "clothing", "apparel", "outfit", "style", "wear"],
        "travel": ["travel", "trip", "holiday", "vacation", "flight", "hotel"],
        "finance": ["finance", "invest", "money", "loan", "credit", "insurance"],
        "parenting": ["parenting", "baby", "toddler", "child", "mom", "dad"],
        "gaming": ["gaming", "game", "esports", "console", "peripheral", "gamer"],
        "education": ["education", "edtech", "course", "learn", "study", "school"],
        "beauty": ["beauty", "makeup", "lipstick", "foundation", "cosmetic"],
        "wellness": ["wellness", "yoga", "meditation", "mindfulness", "ayurved"],
    }
    for niche, kws in niche_keywords.items():
        if any(kw in text for kw in kws):
            result["niche"] = niche
            break

    # country
    if any(w in text for w in ["india", "indian", "₹", "inr", "rupee"]):
        result["target_country"] = "India"
    elif any(w in text for w in ["us", "usa", "united states", "american", "$"]):
        result["target_country"] = "United States"
    elif any(w in text for w in ["uk", "united kingdom", "british", "£"]):
        result["target_country"] = "United Kingdom"
    elif any(w in text for w in ["uae", "dubai", "emirates"]):
        result["target_country"] = "UAE"
    elif any(w in text for w in ["global", "worldwide", "international"]):
        result["target_country"] = "global"

    # age
    age_match = re.search(r"\b(\d{2})\s*[-–to]+\s*(\d{2})\b", text)
    if age_match:
        result["target_age_bracket"] = f"{age_match.group(1)}-{age_match.group(2)}"

    # gender
    if any(w in text for w in ["women", "female", "girl", "lady", "ladies"]):
        result["target_gender"] = "female"
    elif any(w in text for w in ["men", "male", "man", "guys", "boy"]):
        result["target_gender"] = "male"

    # budget tier (INR)
    budget_match = re.search(r"[₹rs\.]*\s*(\d[\d,\.]*)\s*k?\b", text)
    if budget_match:
        raw = budget_match.group(1).replace(",", "").replace(".", "")
        amount = int(raw)
        if "k" in text[budget_match.start(): budget_match.end() + 2]:
            amount *= 1000
        if amount < 50_000:
            result["budget_tier"] = "nano"
        elif amount <= 200_000:
            result["budget_tier"] = "micro"
        else:
            result["budget_tier"] = "macro"

    # platform
    if "instagram" in text and "youtube" not in text:
        result["platform_preference"] = "Instagram"
    elif "youtube" in text and "instagram" not in text:
        result["platform_preference"] = "YouTube"
    elif "instagram" in text and "youtube" in text:
        result["platform_preference"] = "any"

    # content style
    style_keywords = {
        "UGC reviews": ["ugc", "review", "honest review", "user generated"],
        "educational": ["educational", "educate", "tutorial", "how-to", "how to", "teach"],
        "entertainment": ["entertainment", "funny", "comedy", "viral", "entertain"],
        "lifestyle": ["lifestyle", "day in life", "daily"],
        "unboxing": ["unboxing", "unbox"],
    }
    for style, kws in style_keywords.items():
        if any(kw in text for kw in kws):
            result["content_style"] = style
            break

    return result


# ---------------------------------------------------------------------------
# LLM-based parser
# ---------------------------------------------------------------------------


def _parse_with_llm(brief: str) -> dict[str, Any]:
    """Call Anthropic Claude to extract structured fields."""
    try:
        import anthropic  # lazy import so the app works without the library
    except ImportError as exc:
        raise RuntimeError("anthropic package not installed") from exc

    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY not set")

    client = anthropic.Anthropic(api_key=api_key)

    system_prompt = (
        "You are a marketing brief parser. Extract structured fields from the campaign brief. "
        "Respond ONLY with a valid JSON object, no markdown, no explanation."
    )
    user_prompt = (
        "Extract these fields from this brief:\n"
        "- niche (string, e.g. 'skincare')\n"
        "- target_country (string)\n"
        "- target_age_bracket (string, e.g. '18-24' or '18-30')\n"
        "- target_gender (string: 'female', 'male', or 'any')\n"
        "- budget_tier (string: 'nano' for <50k, 'micro' for 50k-200k, 'macro' for 200k+, in INR)\n"
        "- platform_preference (string: 'Instagram', 'YouTube', 'any')\n"
        "- content_style (string e.g. 'UGC reviews', 'educational')\n\n"
        f"Brief: {brief}\n\nJSON only:"
    )

    message = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=512,
        messages=[{"role": "user", "content": user_prompt}],
        system=system_prompt,
    )
    raw_text: str = message.content[0].text.strip()

    # Strip markdown code fences if the model adds them despite instructions
    raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
    raw_text = re.sub(r"\s*```$", "", raw_text)

    parsed: dict[str, Any] = json.loads(raw_text)
    # Fill in any missing keys with defaults
    for key, default in _DEFAULTS.items():
        parsed.setdefault(key, default)
    return parsed


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def parse_brief(brief_text: str) -> dict[str, Any]:
    """
    Parse a raw campaign brief into structured fields.

    Tries Anthropic Claude first; gracefully falls back to keyword extraction
    if the API key is absent, the call fails, or JSON parsing fails.

    Returns a dict with keys:
        niche, target_country, target_age_bracket, target_gender,
        budget_tier, platform_preference, content_style
    """
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        logger.info("ANTHROPIC_API_KEY not set — using keyword fallback for brief parsing.")
        return _keyword_extract(brief_text)

    try:
        result = _parse_with_llm(brief_text)
        logger.info("Brief parsed via Anthropic Claude.")
        return result
    except Exception as exc:
        logger.warning("LLM brief parsing failed (%s) — falling back to keyword extraction.", exc)
        return _keyword_extract(brief_text)
