# WORKSHOP EXERCISE: Complete the TODO sections below
"""
Earnings Call MCP Server — skeleton for workshop participants.

Your job: implement the four MCP tools so that Claude can query the Qdrant
collection of earnings call transcripts.

How to run once you're done:
    python mcp_server/server.py

To register with Claude Desktop / Claude Code first run:
    python cli/setup_mcp.py install
"""

import base64
import json
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from qdrant_client import models

# Load environment variables from .env
load_dotenv()

# ── Third-party imports ──────────────────────────────────────────────────────
from mcp.server.fastmcp import FastMCP
from qdrant_client import QdrantClient

# Local embedding helper (handles caching for offline mode)
from mcp_server.embeddings import embed_query

# ── Configuration (from .env) ─────────────────────────────────────────────────
QDRANT_URL: str | None = os.getenv("QDRANT_URL") or None
QDRANT_API_KEY: str | None = os.getenv("QDRANT_API_KEY") or None
QDRANT_PATH: str | None = os.getenv("QDRANT_PATH") or None
COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "earnings_calls")
CLIPS_DIR: Path = Path(os.getenv("CLIPS_DIR", "./data/audio_clips"))
ASKNEWS_CACHE_DIR: Path = Path("./data/asknews_cache")

# ── Qdrant client ────────────────────────────────────────────────────────────
if QDRANT_URL:
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
else:
    client = QdrantClient(path=QDRANT_PATH or "./data/qdrant_storage")

# ── FastMCP app ───────────────────────────────────────────────────────────────
mcp = FastMCP("earnings-call-server")


# ─────────────────────────────────────────────────────────────────────────────
# Tool 1: search_earnings
# ─────────────────────────────────────────────────────────────────────────────


@mcp.tool()
def search_earnings(
    query: str,
    ticker: str | None = None,
    date_range: str | None = None,
) -> list[dict[str, Any]]:
    """
    Semantic search over earnings call transcripts stored in Qdrant.

    Args:
        query:      Natural-language question, e.g. "data center demand outlook"
        ticker:     Optional stock ticker to restrict results, e.g. "NVDA"
        date_range: Optional ISO date range "YYYY-MM-DD:YYYY-MM-DD"
                    e.g. "2023-01-01:2024-01-01"

    Returns:
        List of matching transcript chunks with metadata and relevance scores.
    """
    # TODO Step 1: Embed the query text into a vector.
    #   Use the embed_query() function imported above.
    #   It returns a list[float] of length 3072 from Gemini Embedding 2
    #   (multimodal — text and audio share this vector space).
    #
    query_vector = embed_query(query)

    # TODO Step 2: Build an optional Qdrant filter.
    #   You only need a filter when ticker or date_range is provided.
    #   Qdrant filter structure:
    #
    #   from qdrant_client.models import Filter, FieldCondition, MatchValue, DatetimeRange
    #
    #   To filter by ticker:
    #       FieldCondition(key="ticker", match=MatchValue(value=ticker))
    #
    #   To filter by date range — the "date" payload field is indexed as
    #   DATETIME, so use DatetimeRange (NOT the numeric Range). It accepts
    #   ISO date strings:
    #       Parse date_range.split(":") → [start_date, end_date]
    #       FieldCondition(key="date", range=DatetimeRange(gte=start_date, lte=end_date))
    #
    #   Wrap conditions in Filter(must=[...]) if you have any.
    #
    #   STRETCH — recency boosting: add a `boost_recency: bool = False` arg and,
    #   when set, rerank with the Query API formula
    #       final = $score + 0.3 * exp_decay(now - date)
    #   using prefetch + FormulaQuery. See implementation_guide.md (Exercise 5)
    #   and server_solution.py for the full pattern.
    filters: list[models.Condition] = []
    if ticker:
        filters.append(
            models.FieldCondition(
                key="ticker", match=models.MatchValue(value=ticker.upper())
            )
        )

    if date_range:
        start_date, end_date = [
            datetime.fromisoformat(date) for date in date_range.split(":")
        ]

        filters.append(
            models.FieldCondition(
                key="date", range=models.DatetimeRange(gte=start_date, lte=end_date)
            )
        )

    qdrant_filter = models.Filter(must=filters) if filters else None

    # TODO Step 3: Run the vector search.
    #   The collection stores TWO named vectors per chunk — `text` and
    #   `audio` — both produced by gemini-embedding-2 in the same shared
    #   space. Pass `using="text"` so Qdrant searches against the text
    #   vector. Swap to `using="audio"` for audio→audio retrieval later.
    #
    #   results = client.query_points(
    #       collection_name=COLLECTION_NAME,
    #       query=query_vector,
    #       using="text",
    #       query_filter=qdrant_filter,   # None if no filter
    #       limit=5,
    #       with_payload=True,
    #   )
    #
    #   Each result has: .id, .score, .payload (dict)

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        using="text",
        query_filter=qdrant_filter,
        limit=5,
        with_payload=True,
    )

    return [
        {
            "point_id": str(r.id),
            "ticker": r.payload.get("ticker"),
            "company": r.payload.get("company"),
            "quarter": r.payload.get("quarter"),
            "year": r.payload.get("year"),
            "chunk_text": r.payload.get("chunk_text"),
            "speaker": r.payload.get("speaker"),
            "start_time": r.payload.get("start_time"),
            "score": r.score,
        }
        for r in results.points
        if r.payload
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Tool 2: get_audio_clip
# ─────────────────────────────────────────────────────────────────────────────


@mcp.tool()
def get_audio_clip(point_id: str) -> dict[str, Any]:
    """
    Retrieve a base64-encoded audio clip for a specific transcript chunk.

    Looks up the point in Qdrant to get its time offsets, then returns the
    pre-sliced audio clip from data/audio_clips/{point_id}.mp3 if it exists.

    Args:
        point_id: UUID of the Qdrant point returned by search_earnings.

    Returns:
        Dict with keys: point_id, ticker, audio_base64, start_time,
        end_time, format.  On error, returns {"error": "<message>"}.
    """
    # TODO: Implement get_audio_clip
    #
    # Step 1: Retrieve the point from Qdrant
    points = client.retrieve(
        collection_name=COLLECTION_NAME,
        ids=[point_id],
        with_payload=True,
    )
    if not points:
        return {"error": f"Point {point_id} not found"}
    payload = points[0].payload
    #
    # Step 2: Check if a pre-sliced clip exists
    clip_path = CLIPS_DIR / f"{point_id}.mp3"
    audio_b64 = ""
    if clip_path.exists():
        audio_b64 = base64.b64encode(clip_path.read_bytes()).decode()
        return {
            "point_id": point_id,
            "ticker": payload.get("ticker") if payload else None,
            "audio_base64": audio_b64,
            "start_time": payload.get("start_time") if payload else None,
            "end_time": payload.get("end_time") if payload else None,
            "format": "mp3",
        }
    #
    # Step 3: If no clip file, return a helpful error
    return {
        "error": (
            f"No pre-sliced clip found for {point_id}. "
            "Run the ingestion pipeline or slice manually."
        )
    }


# ─────────────────────────────────────────────────────────────────────────────
# Tool 3: get_news_context
# ─────────────────────────────────────────────────────────────────────────────


@mcp.tool()
def get_news_context(point_id: str) -> dict[str, Any]:
    """
    Return AskNews articles relevant to the earnings call chunk.

    Looks up the point, extracts ticker and date, then reads the pre-fetched
    AskNews cache file.  Falls back to a live AskNews API call if the cache
    file is missing and credentials are available.

    Args:
        point_id: UUID of the Qdrant point returned by search_earnings.

    Returns:
        Dict with keys: ticker, date, articles (list of article dicts).
        On error, returns {"error": "<message>"}.
    """
    try:
        # Step 1: Retrieve the point from Qdrant
        points = client.retrieve(
            collection_name=COLLECTION_NAME,
            ids=[point_id],
            with_payload=True,
        )
        if not points:
            return {"error": f"Point {point_id} not found"}

        payload = points[0].payload
        if payload is None:
            return {"error": f"Point {point_id} has no payload"}

        # Step 2: Extract context fields from the payload
        ticker: str = payload.get("ticker", "")
        company: str = payload.get("company", "")
        quarter: str = payload.get("quarter", "")
        year: int = payload.get("year", 0)
        date: str = payload.get("date", "")  # "YYYY-MM-DD"
        speaker: str = payload.get("speaker", "")
        chunk_text: str = payload.get("chunk_text", "")

        # Step 3: Check the on-disk AskNews cache first.
        # The ingestion pipeline writes one file per chunk keyed by point_id.
        cache_path = ASKNEWS_CACHE_DIR / f"{ticker}_{date}_{point_id}.json"
        if cache_path.exists():
            return json.loads(cache_path.read_text())

        # Step 4: No cache — try a live AskNews DeepNews call.
        asknews_key = os.getenv("ASKNEWS_API_KEY", "")
        if not asknews_key:
            return {
                "ticker": ticker,
                "date": date,
                "articles": [],
                "note": (
                    "No AskNews cache found and ASKNEWS_API_KEY not set. "
                    "Run ingest/04_build_asknews_context.py to pre-populate the cache."
                ),
            }

        from asknews_sdk import AskNewsSDK  # noqa: PLC0415
        from asknews_sdk.dto.deepnews import (  # noqa: PLC0415
            AnthropicTextDelta,
            ContentBlockDeltaEvent,
            CreateDeepNewsResponseStreamChunkV2,
            CreateDeepNewsResponseStreamSource,
            CreateDeepNewsResponseStreamSourcesNewsSource,
            CreateDeepNewsResponseStreamSourcesWebSource,
        )

        ask = AskNewsSDK(api_key=asknews_key)
        call_dt = datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=timezone.utc)

        prompt = (
            f"Use the search_news, search_x_twitter, search_wikipedia, and search_google "
            f"tools to find information relevant to this specific moment from the "
            f"{company} ({ticker}) {quarter} {year} earnings call on {date}.\n\n"
            f"The speaker is {speaker}, and they said:\n\"{chunk_text}\"\n\n"
            f"Search for news/tweets ±7 days around {call_dt.date()} that explain the macro "
            f"events, market conditions, or company-specific news providing context for what "
            f"{speaker} was discussing."
        )

        response = ask.chat.get_deep_news(
            messages=[{"role": "user", "content": prompt}],
            search_depth=1,
            max_depth=4,
            sources=["asknews", "google", "x", "wiki"],
            stream=True,
            return_sources=True,
            model="claude-sonnet-4-6",
            engine="v2.0",
            only_cited_sources=True,
        )

        full_text_parts: list[str] = []
        articles: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for message in response:
            if isinstance(message, CreateDeepNewsResponseStreamChunkV2):
                event = message.choices[0].delta
                if isinstance(event, ContentBlockDeltaEvent) and isinstance(
                    event.delta, AnthropicTextDelta
                ):
                    full_text_parts.append(event.delta.text)
                continue

            if not isinstance(message, CreateDeepNewsResponseStreamSource):
                continue

            if isinstance(message.source, CreateDeepNewsResponseStreamSourcesNewsSource):
                item = message.source.data
                aid = str(item.article_id)
                if aid in seen_ids:
                    continue
                articles.append(
                    {
                        "title": item.eng_title or item.title,
                        "summary": item.summary,
                        "sentiment": item.sentiment,
                        "source": item.source_id,
                        "url": str(item.article_url),
                        "published_at": str(item.pub_date),
                    }
                )
                seen_ids.add(aid)

            elif isinstance(
                message.source, CreateDeepNewsResponseStreamSourcesWebSource
            ):
                item = message.source.data
                aid = str(item.url)
                if aid in seen_ids:
                    continue
                articles.append(
                    {
                        "title": item.title,
                        "summary": " ".join(item.key_points)
                        if item.key_points
                        else item.raw_text,
                        "source": item.source,
                        "url": str(item.url),
                        "published_at": item.published,
                    }
                )
                seen_ids.add(aid)

        # Extract the model's final analysis from the streamed text.
        full_text = "".join(full_text_parts)
        start = full_text.find("<final_answer>")
        end = full_text.find("</final_answer>")
        analysis = (
            full_text[start + len("<final_answer>") : end].strip()
            if start != -1 and end != -1
            else full_text.strip()
        )

        result = {
            "ticker": ticker,
            "date": date,
            "window": f"{(call_dt - timedelta(days=7)).date()} → {call_dt.date()}",
            "analysis": analysis,
            "articles": articles,
        }

        # Cache for offline reuse next time.
        ASKNEWS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(result, indent=2))

        return result

    except Exception as exc:
        return {"error": str(exc)}


# ─────────────────────────────────────────────────────────────────────────────
# Tool 4: recommend_similar
# ─────────────────────────────────────────────────────────────────────────────


@mcp.tool()
def recommend_similar(point_id: str) -> list[dict[str, Any]]:
    """
    Find transcript chunks that are semantically similar to a given chunk.

    Uses Qdrant's recommendation API (positive example = the given point)
    to surface related content, which may be from other quarters or tickers.

    Args:
        point_id: UUID of the Qdrant point to use as the reference.

    Returns:
        List of up to 5 similar chunks with point_id, ticker, chunk_text,
        score, quarter, year.  On error, returns [{"error": "<message>"}].
    """
    try:
        # Step 1: Fetch the seed point's stored vectors. For named-vector
        # collections, with_vectors=True returns pts[0].vector as a dict like
        # {"text": [...], "audio": [...]}. Use the text vector for topical sim.
        pts = client.retrieve(
            collection_name=COLLECTION_NAME,
            ids=[point_id],
            with_vectors=True,
        )
        if not pts:
            return [{"error": f"Point {point_id} not found"}]

        seed_vectors = pts[0].vector
        seed_text = (
            seed_vectors["text"] if isinstance(seed_vectors, dict) else seed_vectors
        )

        # Step 2: Search for nearest neighbours, excluding the seed itself.
        results = client.query_points(
            collection_name=COLLECTION_NAME,
            query=seed_text,
            using="text",
            query_filter=models.Filter(
                must_not=[models.HasIdCondition(has_id=[point_id])]
            ),
            limit=5,
            with_payload=True,
        )

        # Step 3: Format and return the results.
        return [
            {
                "point_id": str(r.id),
                "ticker": payload.get("ticker"),
                "chunk_text": payload.get("chunk_text"),
                "score": r.score,
                "quarter": payload.get("quarter"),
                "year": payload.get("year"),
            }
            for r in results.points
            for payload in [r.payload or {}]
        ]

    except Exception as exc:
        return [{"error": str(exc)}]


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    mcp.run(transport="stdio")
