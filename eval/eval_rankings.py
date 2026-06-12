"""
Evaluation script for the Creator Discovery Engine.

Requires the FastAPI server to be running:
    uvicorn app.main:app --reload

Metrics:
    niche_precision@5  — fraction of top-5 results whose niche_tags overlap
                         with the campaign's expected niches
    country_precision@5 — fraction of top-5 results whose audience_country
                          matches the campaign's expected country
"""

from __future__ import annotations

import sys
from typing import Any

import requests

BASE_URL = "http://localhost:8000"

# ---------------------------------------------------------------------------
# Test campaigns
# ---------------------------------------------------------------------------

TEST_CAMPAIGNS: list[dict[str, Any]] = [
    {
        "campaign_id": "camp_001",
        "brief": (
            "D2C skincare brand targeting women aged 18-30 in India. "
            "We want honest UGC-style reviews for our new vitamin-C serum. "
            "Budget ₹80,000. Prefer Instagram creators."
        ),
        "expected_top_creator_niches": ["skincare", "beauty", "wellness", "D2C beauty"],
        "expected_country": "India",
    },
    {
        "campaign_id": "camp_002",
        "brief": (
            "Fitness supplement brand launching a new whey protein. "
            "Target audience: men 20-35 in India, fitness enthusiasts. "
            "Looking for educational content and workout integration. "
            "Budget ₹1,20,000. Both Instagram and YouTube creators welcome."
        ),
        "expected_top_creator_niches": ["fitness", "gym", "nutrition", "health", "workout"],
        "expected_country": "India",
    },
    {
        "campaign_id": "camp_003",
        "brief": (
            "Food delivery app expanding to Tier-2 Indian cities. "
            "Need relatable food creators who do honest restaurant and "
            "food delivery reviews. Target 18-34 age group, any gender. "
            "Budget ₹60,000. Instagram preferred."
        ),
        "expected_top_creator_niches": ["food", "recipes", "cooking", "foodie", "restaurant reviews"],
        "expected_country": "India",
    },
    {
        "campaign_id": "camp_004",
        "brief": (
            "EdTech startup offering coding courses for beginners. "
            "Target college students and early professionals, 18-28 age group, "
            "India-focused, any gender. Want educational and tutorial-style content. "
            "Budget ₹40,000. YouTube creators preferred."
        ),
        "expected_top_creator_niches": ["education", "edtech", "study tips", "career advice", "online learning"],
        "expected_country": "India",
    },
    {
        "campaign_id": "camp_005",
        "brief": (
            "Gaming peripheral brand launching a new mechanical keyboard. "
            "Target male gamers aged 16-28 globally. "
            "Want unboxing and honest review content on YouTube. "
            "Budget $800."
        ),
        "expected_top_creator_niches": ["gaming", "esports", "game reviews", "unboxing", "console gaming"],
        "expected_country": "global",
    },
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def niche_overlap(result_tags: list[str], expected_niches: list[str]) -> bool:
    """True if any result tag matches any expected niche (case-insensitive partial)."""
    result_lower = [t.lower() for t in result_tags]
    expected_lower = [e.lower() for e in expected_niches]
    return any(
        any(exp in res or res in exp for res in result_lower)
        for exp in expected_lower
    )


def country_match(result_country: str, expected_country: str) -> bool:
    if expected_country.lower() == "global":
        return True  # any country is acceptable for global campaigns
    return result_country.lower() == expected_country.lower()


def call_discover(brief: str, top_k: int = 5) -> list[dict[str, Any]]:
    resp = requests.post(
        f"{BASE_URL}/discover",
        json={"brief": brief, "top_k": top_k},
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["results"]


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------


def evaluate() -> None:
    print("\n" + "=" * 68)
    print(f"{'Campaign':<12} {'Niche P@5':>12} {'Country P@5':>14}  Brief (truncated)")
    print("=" * 68)

    overall_niche: list[float] = []
    overall_country: list[float] = []

    for campaign in TEST_CAMPAIGNS:
        cid   = campaign["campaign_id"]
        brief = campaign["brief"]

        try:
            results = call_discover(brief, top_k=5)
        except requests.exceptions.ConnectionError:
            print(
                f"[ERROR] Cannot connect to {BASE_URL}. "
                "Make sure the server is running: uvicorn app.main:app --reload"
            )
            sys.exit(1)
        except Exception as exc:
            print(f"[ERROR] {cid}: {exc}")
            continue

        niche_hits = sum(
            1 for r in results
            if niche_overlap(r["niche_tags"], campaign["expected_top_creator_niches"])
        )
        country_hits = sum(
            1 for r in results
            if country_match(r["audience_country"], campaign["expected_country"])
        )

        n_at_5 = niche_hits / len(results) if results else 0.0
        c_at_5 = country_hits / len(results) if results else 0.0

        overall_niche.append(n_at_5)
        overall_country.append(c_at_5)

        brief_short = brief[:45].replace("\n", " ") + "…"
        print(f"{cid:<12} {n_at_5:>12.2f} {c_at_5:>14.2f}  {brief_short}")

    print("-" * 68)
    avg_niche   = sum(overall_niche) / len(overall_niche) if overall_niche else 0.0
    avg_country = sum(overall_country) / len(overall_country) if overall_country else 0.0
    print(f"{'AVERAGE':<12} {avg_niche:>12.2f} {avg_country:>14.2f}")
    print("=" * 68 + "\n")


if __name__ == "__main__":
    evaluate()
