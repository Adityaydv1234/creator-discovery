# Creator Discovery Engine

A production-style influencer discovery API that accepts a raw marketing campaign brief and returns the most relevant creators from a dataset of 300 synthetic profiles. The system combines hybrid retrieval (BM25 + dense semantic search fused via Reciprocal Rank Fusion) with a multi-signal re-ranker that scores creators on semantic relevance, niche fit, audience demographics, and engagement quality — then explains each recommendation in a human-readable one-liner.

---

## Architecture

The pipeline has four sequential layers:

```
Raw Campaign Brief
        │
        ▼
┌───────────────────┐
│  1. Brief Parser  │  LLM (Claude) or keyword fallback
│  brief_parser.py  │  → niche, country, age, gender, budget, platform
└────────┬──────────┘
         │  structured fields
         ▼
┌────────────────────────────────────────────────┐
│            2. Hybrid Retrieval                 │
│              retrieval.py                      │
│                                                │
│  ┌─────────────┐       ┌──────────────────┐   │
│  │  BM25 Index │ top50 │  Dense Index     │   │
│  │  (rank_bm25)│──────▶│  (MiniLM-L6-v2) │   │
│  └─────────────┘       └──────────────────┘   │
│          │                      │              │
│          └──────────┬───────────┘              │
│                     ▼                          │
│              RRF Fusion (k=60)                 │
│              → top 100 candidates              │
└────────────────────┬───────────────────────────┘
                     │
                     ▼
┌────────────────────────────────────────────────┐
│         3. Multi-Signal Re-Ranker              │
│              ranking.py                        │
│                                                │
│  semantic (0.40) × normalised RRF score        │
│  niche    (0.25) × direct/partial tag match    │
│  audience (0.20) × country + age + gender      │
│  engagement(0.15)× normalised rate − fraud penalty│
│                                                │
│  → top_k ranked creators with signal scores   │
└────────────────────┬───────────────────────────┘
                     │
                     ▼
┌───────────────────────────────┐
│  4. Template Explanation      │
│     explainer.py              │
│  → one-liner per creator      │
└───────────────────────────────┘
                     │
                     ▼
            JSON API Response
```

---

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set your API key (optional — needed for LLM brief parsing)

```bash
cp .env.example .env
# Edit .env and set ANTHROPIC_API_KEY=sk-ant-...
```

If you skip this, the system still works using keyword-based brief parsing.

### 3. Generate the synthetic creator dataset

```bash
python data/generate_data.py
```

This creates `data/creators.json` with 300 synthetic creator profiles.

### 4. Start the API server

```bash
uvicorn app.main:app --reload
```

The server starts at `http://localhost:8000`. On first startup it will:
- Load `creators.json`
- Download and cache the `all-MiniLM-L6-v2` model (~90 MB, once only)
- Build BM25 and dense indexes (takes ~10–20 seconds)

### 5. Call the API

**Health check:**
```bash
curl http://localhost:8000/health
```

**Discover creators:**
```bash
curl -X POST http://localhost:8000/discover \
  -H "Content-Type: application/json" \
  -d '{
    "brief": "D2C skincare brand, launching a vitamin-C serum, targeting women 18-30 in India, Rs50k budget, want honest UGC-style reviews",
    "top_k": 10
  }'
```

**Interactive API docs:** `http://localhost:8000/docs`

### 6. Run the evaluation suite

```bash
# (server must be running in another terminal)
python eval/eval_rankings.py
```

### 7. Explore with the notebook

```bash
jupyter notebook notebooks/test_api.ipynb
```

---

## Design Decisions

### Why hybrid search over pure semantic?

Pure semantic (dense) search captures meaning and synonyms well but can miss exact keyword matches — e.g. a brief mentioning "UGC reviews" should strongly surface creators with that exact phrase in their bios. BM25 excels at exact term matching. Combining both via RRF gives you the best of both worlds: conceptual similarity *plus* lexical precision, which is critical for a domain-specific corpus like creator discovery.

### Why RRF over weighted score fusion for retrieval?

Weighted score fusion requires calibrating the magnitude of BM25 and cosine scores, which live on different scales and are sensitive to corpus size and query length. RRF is rank-based — it only cares about the *ordering* each retriever produces, not the raw scores. This makes it robust to distribution shifts, easy to reason about, and consistently outperforms naive score fusion in practice (as shown in the original Cormack et al. 2009 paper).

### Why are ranking weights configurable?

The `WEIGHTS` dict in `ranking.py` is the product's central knob. Different campaigns have fundamentally different priorities:
- A brand-awareness campaign cares most about reach (engagement weight up)
- A performance campaign targeting a specific demographic cares most about audience match
- A niche product launch needs tight niche alignment above all else

Keeping weights in one place means a non-engineer product manager can tune them without touching logic code.

### Why template-based explanations over LLM-generated?

Three reasons: (1) **Latency** — calling an LLM for every result in the top-10 adds 2–5 seconds to each API response. (2) **Cost** — at scale, per-result LLM calls become expensive. (3) **Consistency** — template logic is deterministic, auditable, and testable. The one-liner is anchored to real data fields, so it cannot hallucinate. LLM generation adds value for longer narrative explanations, but is overkill for a one-sentence summary.

---

## Evaluation Approach

**Current eval (`eval/eval_rankings.py`)** measures:
- `niche_precision@5`: fraction of top-5 results with niche overlap with expected campaign niches
- `country_precision@5`: fraction of top-5 results matching expected audience country

**With real data, you'd use NDCG@k (Normalised Discounted Cumulative Gain):**

NDCG rewards relevant results appearing higher in the list. You'd need human-annotated *relevance scores* per (campaign, creator) pair — e.g. brand managers rating creators 0-3 (not relevant / borderline / relevant / highly relevant). Then:

```
DCG@k  = Σ (rel_i / log2(i+1))  for i = 1..k
IDCG@k = DCG of ideal ranking
NDCG@k = DCG@k / IDCG@k
```

Ground truth could be collected from:
- Past campaign performance data (which creators drove actual conversions)
- Brand manager preference judgements via a simple annotation UI
- A/B test results from the discovery tool itself

---

## What I'd Do With Another Week

1. **Fine-tuned embeddings**: Replace `all-MiniLM-L6-v2` with a model fine-tuned on (campaign brief, creator profile) pairs using contrastive learning (e.g. SimCSE or bi-encoder fine-tuning on past successful campaigns). This would significantly improve retrieval recall for domain-specific vocabulary.

2. **Real audience demographic APIs**: Integrate with actual platform APIs (Instagram Graph API, YouTube Analytics) to get verified audience data instead of synthetic fields. This would make the audience_score signal dramatically more reliable.

3. **Budget-aware hard filters**: Add pre-filtering before retrieval — e.g. nano tier for <₹50k budgets should hard-filter out macro creators. Currently the ranking just down-weights mismatches, but for budget constraints, a hard cutoff is more appropriate.

4. **Past campaign performance signals**: If a creator previously drove strong CTR/conversion for similar brands, that signal should be incorporated as a 5th ranking dimension. Even simple features like "worked with category X before" improve ranking quality significantly.

5. **Multi-modal content analysis**: Embed creator thumbnails/cover images to detect visual style alignment with brand aesthetics — e.g. a luxury brand wants aspirational visuals, a D2C brand wants raw/authentic UGC aesthetics.

---

## Known Limitations / Rough Edges

- **Synthetic data**: The 300 creators are generated from templates. Real creator discovery needs actual platform data with verified metrics.
- **Single dense model**: `all-MiniLM-L6-v2` is a general-purpose model, not trained on influencer marketing vocabulary. Domain-specific terms like "UGC", "D2C", "macro influencer" may not be represented optimally.
- **No persistence**: Indexes are in-memory. A restart rebuilds everything (~10-20 seconds). For production, persist embeddings with numpy `.npy` files or a vector store.
- **No authentication**: The API has no auth layer — add API key middleware before deploying.
- **Keyword fallback is shallow**: The regex-based brief parser can miss nuanced briefs. The LLM parser is strongly preferred in production.
- **Gender signal is coarse**: The `audience_gender_split` field is a single string like `"70F-30M"`. Real gender analysis from platform APIs is more granular and reliable.
- **No pagination**: `/discover` returns at most 50 results. For a real product, cursor-based pagination would be needed.
