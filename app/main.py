"""
FastAPI application entry point.

Startup: loads creators.json and builds BM25 + dense indexes (once).
Endpoints:
  POST /discover  — main discovery pipeline
  GET  /health    — liveness check
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncGenerator

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.brief_parser import parse_brief
from app.explainer import generate_explanation
from app.models import (
    CreatorResult,
    DiscoverRequest,
    DiscoverResponse,
    HealthResponse,
    SignalScores,
)
from app.ranking import rerank
from app.retrieval import build_indexes, retrieve

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------

_app_state: dict[str, Any] = {"creators": [], "ready": False}

DATA_PATH = Path(__file__).parent.parent / "data" / "creators.json"

# ---------------------------------------------------------------------------
# Lifespan — index building happens exactly once at startup
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    logger.info("Loading creator data from %s", DATA_PATH)
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"creators.json not found at {DATA_PATH}. "
            "Run: python data/generate_data.py"
        )
    creators: list[dict[str, Any]] = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    _app_state["creators"] = creators

    logger.info("Building BM25 + dense indexes for %d creators…", len(creators))
    build_indexes(creators)
    _app_state["ready"] = True
    logger.info("Indexes ready. Server is live.")

    yield  # app runs here

    logger.info("Shutting down.")


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Creator Discovery Engine",
    description="Hybrid retrieval + multi-signal ranking for influencer discovery.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        creators_loaded=len(_app_state["creators"]),
    )


@app.post("/discover", response_model=DiscoverResponse, tags=["discovery"])
async def discover(request: DiscoverRequest) -> DiscoverResponse:
    if not _app_state["ready"]:
        raise HTTPException(status_code=503, detail="Indexes not ready yet.")

    # 1. Parse brief
    parsed_brief = parse_brief(request.brief)
    logger.info("Parsed brief: %s", parsed_brief)

    # 2. Hybrid retrieval (broader pool for re-ranker)
    retrieval_k = min(100, len(_app_state["creators"]))
    candidates = retrieve(request.brief, top_k=retrieval_k)
    logger.info("Retrieved %d candidates.", len(candidates))

    # 3. Multi-signal re-rank
    ranked = rerank(candidates, parsed_brief, top_k=request.top_k)

    # 4. Build response objects
    results: list[CreatorResult] = []
    for rank_idx, creator in enumerate(ranked, start=1):
        signal_scores = creator["signal_scores"]
        explanation = generate_explanation(creator, parsed_brief, signal_scores)

        results.append(
            CreatorResult(
                rank=rank_idx,
                creator_id=creator["id"],
                name=creator["name"],
                platform=creator["platform"],
                niche_tags=creator["niche_tags"],
                follower_count=creator["follower_count"],
                engagement_rate=creator["engagement_rate"],
                audience_country=creator["audience_country"],
                final_score=creator["final_score"],
                signal_scores=SignalScores(**signal_scores),
                explanation=explanation,
                is_suspicious=creator.get("is_suspicious", False),
            )
        )

    return DiscoverResponse(
        results=results,
        parsed_brief=parsed_brief,
        total_candidates_considered=len(candidates),
    )
