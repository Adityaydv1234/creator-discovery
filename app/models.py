"""Pydantic v2 models for request / response."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------------


class DiscoverRequest(BaseModel):
    brief: str = Field(..., min_length=10, description="Raw campaign brief text")
    top_k: int = Field(default=10, ge=1, le=50, description="Number of results to return")


# ---------------------------------------------------------------------------
# Response
# ---------------------------------------------------------------------------


class SignalScores(BaseModel):
    semantic: float
    niche: float
    audience: float
    engagement: float


class CreatorResult(BaseModel):
    rank: int
    creator_id: str
    name: str
    platform: str
    niche_tags: list[str]
    follower_count: int
    engagement_rate: float
    audience_country: str
    final_score: float
    signal_scores: SignalScores
    explanation: str
    is_suspicious: bool


class DiscoverResponse(BaseModel):
    results: list[CreatorResult]
    parsed_brief: dict[str, Any]
    total_candidates_considered: int


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    status: str
    creators_loaded: int
