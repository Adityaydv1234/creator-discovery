"""
Synthetic creator data generator.
Run: python data/generate_data.py
Produces: data/creators.json with 300 creator objects.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

from faker import Faker

fake = Faker("en_IN")
random.seed(42)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

NICHES: dict[str, list[str]] = {
    "skincare": ["skincare", "beauty", "D2C beauty", "wellness", "dermatology"],
    "fitness": ["fitness", "gym", "nutrition", "health", "workout"],
    "food": ["food", "recipes", "cooking", "foodie", "restaurant reviews"],
    "tech": ["tech", "gadgets", "reviews", "unboxing", "software"],
    "fashion": ["fashion", "OOTD", "styling", "streetwear", "luxury fashion"],
    "travel": ["travel", "adventure", "vlogging", "travel photography", "backpacking"],
    "finance": ["finance", "investing", "personal finance", "crypto", "budgeting"],
    "parenting": ["parenting", "mom life", "childcare", "baby products", "family"],
    "gaming": ["gaming", "esports", "game reviews", "streaming", "console gaming"],
    "education": ["education", "edtech", "study tips", "career advice", "online learning"],
}

PLATFORMS = ["Instagram", "YouTube", "both"]
COUNTRIES = (
    ["India"] * 60
    + ["United States"] * 15
    + ["United Kingdom"] * 8
    + ["UAE"] * 7
    + ["Singapore"] * 5
    + ["Malaysia"] * 3
    + ["Australia"] * 2
)
AGE_BRACKETS = ["13-17", "18-24", "25-34", "35-44", "44+"]
CONTENT_STYLES = [
    "UGC reviews",
    "educational",
    "entertainment",
    "lifestyle",
    "tutorials",
    "vlogs",
    "unboxing",
    "comedy skits",
]

SAMPLE_TITLE_TEMPLATES: dict[str, list[str]] = {
    "skincare": [
        "Honest review: Does vitamin C serum actually work?",
        "My morning skincare routine for oily skin",
        "Top 5 affordable moisturizers under ₹500",
        "I tried 30-day retinol challenge — here's what happened",
        "Debunking popular skincare myths",
        "Best sunscreens for Indian skin tones",
        "Drugstore vs luxury: is the price worth it?",
    ],
    "fitness": [
        "30-minute home workout with zero equipment",
        "What I eat in a day as a fitness creator",
        "Beginner's guide to intermittent fasting",
        "My 90-day body transformation — honest update",
        "Best pre-workout foods for morning gym sessions",
        "Top 5 protein supplements reviewed",
        "How I lost 10 kg in 6 months (realistic approach)",
    ],
    "food": [
        "Recreating viral street food at home",
        "5-ingredient healthy breakfast ideas",
        "Restaurant review: is it worth the hype?",
        "Traditional recipes with a modern twist",
        "Budget meal prep for the entire week",
        "Best biryani spots in Bangalore — ranked",
        "Quick 15-minute dinner recipes",
    ],
    "tech": [
        "Unboxing the new flagship phone",
        "Best budget laptops under ₹50,000",
        "Is this gadget worth buying in 2025?",
        "Top 5 productivity apps I use daily",
        "Honest 30-day review of this smartwatch",
        "PC build guide for beginners",
        "Best wireless earbuds compared",
    ],
    "fashion": [
        "5 outfits for a week — same pieces, different looks",
        "Thrift haul: ₹2000 budget styling challenge",
        "Wardrobe essentials every woman needs",
        "How to dress for your body type",
        "Summer fashion trends 2025",
        "High street dupes for luxury brands",
        "Behind the scenes of my photoshoot",
    ],
    "travel": [
        "Solo trip to Ladakh on a ₹15k budget",
        "Underrated hill stations near Delhi",
        "Europe trip vlog — 10 days, 4 countries",
        "Best budget airlines for Indian travellers",
        "How to plan a last-minute trip",
        "Hidden gems in Southeast Asia",
        "Travel hacks that saved me thousands",
    ],
    "finance": [
        "How I built my first ₹1L emergency fund",
        "Beginner's guide to mutual funds",
        "Credit card points hack — earn while spending",
        "5 money mistakes I made in my 20s",
        "Index funds vs active funds — honest comparison",
        "How to file ITR yourself in 2025",
        "Passive income ideas that actually work",
    ],
    "parenting": [
        "Honest review of baby food brands",
        "First year milestones — what to expect",
        "Screen time for toddlers — pediatrician's advice",
        "Best educational toys under ₹500",
        "Working mom morning routine",
        "How we handled sleep regression",
        "Honest talk: postpartum recovery",
    ],
    "gaming": [
        "Best budget gaming setup under ₹30k",
        "Reviewing the most hyped game of 2025",
        "Top 5 FPS games for beginners",
        "Gaming peripheral unboxing and honest review",
        "How I went from noob to top rank",
        "Best mobile games that aren't pay-to-win",
        "My streaming setup tour",
    ],
    "education": [
        "How I cracked UPSC in first attempt",
        "Best online courses for data science in 2025",
        "Study with me — 6 hour Pomodoro session",
        "Resources I used for CAT preparation",
        "How to get a job at a top startup",
        "Best YouTube channels for learning Python",
        "Productivity system that changed my life",
    ],
}


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def lognormal_followers() -> int:
    """Log-normal distribution centred around mid-tier (~50k)."""
    mu = math.log(50_000)
    sigma = 1.2
    val = int(random.lognormvariate(mu, sigma))
    return max(5_000, min(2_000_000, val))


def engagement_for_followers(followers: int) -> float:
    """Inverse correlation: mega influencers 1-2%, nano 6-10%."""
    if followers >= 1_000_000:
        return round(random.uniform(0.8, 2.2), 2)
    elif followers >= 500_000:
        return round(random.uniform(1.5, 3.5), 2)
    elif followers >= 200_000:
        return round(random.uniform(2.0, 4.5), 2)
    elif followers >= 50_000:
        return round(random.uniform(3.0, 6.5), 2)
    elif followers >= 10_000:
        return round(random.uniform(4.5, 9.0), 2)
    else:
        return round(random.uniform(6.0, 12.0), 2)


def avg_views_for_followers(followers: int, platform: str) -> int:
    """Rough rule: views ≈ 15-35% of followers for Instagram, 5-20% for YouTube."""
    if platform == "Instagram":
        rate = random.uniform(0.10, 0.35)
    elif platform == "YouTube":
        rate = random.uniform(0.05, 0.20)
    else:
        rate = random.uniform(0.08, 0.25)
    return max(500, int(followers * rate))


def gender_split() -> str:
    """Return a gender split string like '70F-30M'."""
    f = random.randint(35, 85)
    return f"{f}F-{100 - f}M"


def generate_bio(niche: str, name: str, country: str, platform: str) -> str:
    """Generate a realistic 2-3 sentence bio."""
    platform_str = (
        "Instagram & YouTube" if platform == "both" else platform
    )
    templates = [
        (
            f"{name} is a {niche} creator based in {country}, sharing "
            f"authentic content on {platform_str}. "
            f"With a focus on honest reviews and practical tips, "
            f"they've built a loyal community of engaged followers. "
            f"Collaborations with D2C and lifestyle brands are a core part of their content."
        ),
        (
            f"Passionate about {niche}, {name} creates relatable, research-backed "
            f"content for everyday people in {country}. "
            f"Their {platform_str} feed is a mix of tutorials, product reviews, "
            f"and real-life stories. "
            f"They believe in transparency — no paid partnership goes undisclosed."
        ),
        (
            f"{name} turned their obsession with {niche} into a full-time career. "
            f"Based in {country}, they post consistently on {platform_str} "
            f"and are known for data-driven deep-dives and unfiltered opinions. "
            f"Brands trust them for authentic reach in the {niche} space."
        ),
    ]
    return random.choice(templates)


def pick_niche_tags(primary_niche: str) -> list[str]:
    pool = NICHES[primary_niche]
    n = random.randint(2, min(4, len(pool)))
    return random.sample(pool, n)


def pick_sample_titles(primary_niche: str) -> list[str]:
    pool = SAMPLE_TITLE_TEMPLATES[primary_niche]
    n = random.randint(4, min(5, len(pool)))
    return random.sample(pool, n)


def age_bracket_for_niche(niche: str) -> str:
    """Skew age brackets realistically per niche."""
    weights: dict[str, list[float]] = {
        "skincare":  [0.05, 0.40, 0.35, 0.15, 0.05],
        "fitness":   [0.05, 0.30, 0.40, 0.20, 0.05],
        "food":      [0.03, 0.25, 0.40, 0.25, 0.07],
        "tech":      [0.10, 0.40, 0.35, 0.12, 0.03],
        "fashion":   [0.10, 0.45, 0.30, 0.12, 0.03],
        "travel":    [0.02, 0.25, 0.45, 0.22, 0.06],
        "finance":   [0.01, 0.20, 0.45, 0.27, 0.07],
        "parenting": [0.01, 0.08, 0.40, 0.40, 0.11],
        "gaming":    [0.20, 0.45, 0.28, 0.06, 0.01],
        "education": [0.15, 0.45, 0.30, 0.08, 0.02],
    }
    return random.choices(AGE_BRACKETS, weights=weights.get(niche, [0.05, 0.30, 0.35, 0.20, 0.10]))[0]


# ---------------------------------------------------------------------------
# Main generator
# ---------------------------------------------------------------------------

def generate_creators(n: int = 300) -> list[dict[str, Any]]:
    creators: list[dict[str, Any]] = []
    niches = list(NICHES.keys())

    # Pre-select 15 indices to be suspicious
    suspicious_indices = set(random.sample(range(n), 15))

    for i in range(n):
        primary_niche = niches[i % len(niches)]  # spread evenly, then random
        if i >= len(niches):
            primary_niche = random.choice(niches)

        platform = random.choices(PLATFORMS, weights=[0.50, 0.35, 0.15])[0]
        country = random.choice(COUNTRIES)
        followers = lognormal_followers()

        is_suspicious = i in suspicious_indices
        if is_suspicious:
            # Force suspicious: high followers, but unrealistic engagement
            followers = random.randint(500_001, 1_500_000)
            engagement = round(random.uniform(16.0, 30.0), 2)
        else:
            engagement = engagement_for_followers(followers)

        name = fake.name()
        niche_tags = pick_niche_tags(primary_niche)

        creator: dict[str, Any] = {
            "id": f"creator_{i + 1:03d}",
            "name": name,
            "platform": platform,
            "niche_tags": niche_tags,
            "bio": generate_bio(primary_niche, name, country, platform),
            "follower_count": followers,
            "engagement_rate": engagement,
            "audience_country": country,
            "audience_age_bracket": age_bracket_for_niche(primary_niche),
            "audience_gender_split": gender_split(),
            "content_style": random.choice(CONTENT_STYLES),
            "sample_titles": pick_sample_titles(primary_niche),
            "avg_views": avg_views_for_followers(followers, platform),
            "is_suspicious": is_suspicious,
        }
        creators.append(creator)

    return creators


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    out_path = Path(__file__).parent / "creators.json"
    print("Generating 300 synthetic creators...")
    data = generate_creators(300)
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    suspicious_count = sum(1 for c in data if c["is_suspicious"])
    print(f"Done. Saved {len(data)} creators ({suspicious_count} suspicious) to {out_path}")
