"""
Template-based one-liner explanation generator.

No LLM call — purely deterministic from creator data and signal scores.
"""

from __future__ import annotations

from typing import Any


def _format_number(n: int) -> str:
    """Format follower/view count as human-readable string."""
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    elif n >= 1_000:
        return f"{n / 1_000:.0f}K"
    return str(n)


def _tier_label(follower_count: int) -> str:
    if follower_count >= 1_000_000:
        return "Mega-influencer"
    elif follower_count >= 500_000:
        return "Macro-influencer"
    elif follower_count >= 100_000:
        return "Mid-tier influencer"
    elif follower_count >= 10_000:
        return "Micro-influencer"
    return "Nano-influencer"


def generate_explanation(
    creator: dict[str, Any],
    parsed_brief: dict[str, Any],
    scores: dict[str, float],
) -> str:
    """
    Generate a concise one-liner explanation for why this creator was selected.

    Logic:
      - Identify the strongest signal (niche / audience / engagement)
      - Build a sentence anchored to a specific data fact
      - Append fraud warning if is_suspicious is True
    """
    niche_score      = scores.get("niche", 0.0)
    audience_score   = scores.get("audience", 0.0)
    engagement_score = scores.get("engagement", 0.0)

    # Determine dominant signal
    best_signal = max(
        [("niche", niche_score), ("audience", audience_score), ("engagement", engagement_score)],
        key=lambda x: x[1],
    )[0]

    name         = creator.get("name", "This creator")
    niche_tags   = creator.get("niche_tags", [])
    followers    = creator.get("follower_count", 0)
    eng_rate     = creator.get("engagement_rate", 0.0)
    country      = creator.get("audience_country", "")
    age_bracket  = creator.get("audience_age_bracket", "")
    platform     = creator.get("platform", "")
    content_style = creator.get("content_style", "")
    gender_split  = creator.get("audience_gender_split", "")
    tier          = _tier_label(followers)
    niche_str     = " and ".join(niche_tags[:2]) if niche_tags else "general"

    brief_niche   = parsed_brief.get("niche", "")
    brief_country = parsed_brief.get("target_country", "")
    brief_age     = parsed_brief.get("target_age_bracket", "")

    parts: list[str] = []

    if best_signal == "niche":
        parts.append(
            f"Strong niche match in {niche_str}"
            + (f", aligns with {brief_niche} campaign" if brief_niche else "")
            + f". {tier} on {platform} with {_format_number(followers)} followers."
        )
        if country and brief_country and country.lower() == brief_country.lower():
            parts.append(f"{country}-heavy audience matches campaign target.")

    elif best_signal == "audience":
        country_note = (
            f"{country} audience" if country else "relevant audience"
        )
        age_note = (
            f"{age_bracket} age bracket aligns with {brief_age} target"
            if age_bracket and brief_age
            else f"{age_bracket} age bracket"
        )
        parts.append(
            f"{tier} with {country_note} — {age_note}."
        )
        if gender_split:
            parts.append(f"Audience split: {gender_split}.")

    else:  # engagement is strongest
        parts.append(
            f"{tier} with {eng_rate}% engagement rate"
            + (f" on {platform}" if platform else "")
            + f" ({_format_number(followers)} followers)."
        )
        if content_style:
            parts.append(f"Content style '{content_style}' fits brief requirements.")
        if country and brief_country and country.lower() == brief_country.lower():
            parts.append(f"{country} audience aligns with campaign target.")

    explanation = " ".join(parts)

    if creator.get("is_suspicious", False):
        explanation += " ⚠️ Engagement pattern flagged for review."

    return explanation
