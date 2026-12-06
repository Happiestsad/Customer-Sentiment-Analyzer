"""
PulseLens — Customer Sentiment Analyzer Web Server.

Serves the interactive dashboard UI and JSON/CSV REST APIs via Starlette + Uvicorn.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from sample_data import SAMPLE_REVIEWS
from sentiment_engine import analyze_batch, analyze_review

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
SAMPLES_DIR = BASE_DIR / "samples"


def _parse_uploaded_file(filename: str, content_bytes: bytes) -> list[dict[str, Any]]:
    """Parse CSV or plain-text line-delimited reviews into standardized items."""
    text_data = content_bytes.decode("utf-8-sig", errors="replace")
    ext = Path(filename).suffix.lower()

    if ext == ".csv":
        reader = csv.DictReader(io.StringIO(text_data))
        if not reader.fieldnames:
            return []
        field_map = {f.strip().lower(): f for f in reader.fieldnames if f}
        text_col = next(
            (
                field_map[k]
                for k in ("text", "review", "reviews", "comment", "feedback", "body", "content", "message")
                if k in field_map
            ),
            None,
        )
        # Fallback to longest column if header name is unfamiliar
        if text_col is None:
            text_col = reader.fieldnames[-1]

        product_col = next(
            (field_map[k] for k in ("product", "item", "title", "product_name", "category") if k in field_map),
            None,
        )
        rating_col = next(
            (field_map[k] for k in ("rating", "stars", "score") if k in field_map),
            None,
        )

        items: list[dict[str, Any]] = []
        for idx, row in enumerate(reader, start=1):
            review_text = (row.get(text_col) or "").strip()
            if not review_text:
                continue
            items.append({
                "id": idx,
                "text": review_text,
                "product": (row.get(product_col) or "Uploaded Product").strip() if product_col else "Uploaded Product",
                "rating": row.get(rating_col) if rating_col else None,
            })
        return items

    # Plain text (.txt or unknown): one review per non-empty line
    items = []
    for idx, line in enumerate(text_data.splitlines(), start=1):
        clean = line.strip()
        if clean:
            items.append({"id": idx, "text": clean, "product": "Uploaded Review", "rating": None})
    return items


async def index(request: Request) -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


async def health(request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "engine": "PulseLens NLP v1.0"})


async def api_analyze(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    text = str(payload.get("text", "")).strip()
    if not text:
        return JSONResponse({"error": "Review text cannot be empty."}, status_code=400)

    product = payload.get("product")
    rating = payload.get("rating")
    if rating not in (None, ""):
        try:
            rating = int(rating)
        except (TypeError, ValueError):
            rating = None
    else:
        rating = None

    result = analyze_review(text=text, product=product, rating=rating)
    return JSONResponse(result)


async def api_analyze_batch(request: Request) -> JSONResponse:
    content_type = request.headers.get("content-type", "")

    if "multipart/form-data" in content_type:
        form = await request.form()
        upload = form.get("file")
        if upload is None:
            return JSONResponse({"error": "Missing uploaded file."}, status_code=400)
        raw_bytes = await upload.read()
        items = _parse_uploaded_file(getattr(upload, "filename", "reviews.txt") or "reviews.txt", raw_bytes)
        if not items:
            return JSONResponse({"error": "No valid review rows found in uploaded file."}, status_code=400)
        return JSONResponse(analyze_batch(items))

    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    reviews = payload.get("reviews")
    if not isinstance(reviews, list) or not reviews:
        return JSONResponse({"error": "Provide a non-empty 'reviews' list."}, status_code=400)

    normalized: list[dict[str, Any]] = []
    for idx, r in enumerate(reviews, start=1):
        if isinstance(r, str):
            if r.strip():
                normalized.append({"id": idx, "text": r.strip(), "product": "Batch Review", "rating": None})
        elif isinstance(r, dict):
            text = str(r.get("text", "")).strip()
            if text:
                normalized.append({
                    "id": r.get("id", idx),
                    "text": text,
                    "product": r.get("product") or "Batch Review",
                    "rating": r.get("rating"),
                })

    if not normalized:
        return JSONResponse({"error": "No valid non-empty reviews supplied."}, status_code=400)

    return JSONResponse(analyze_batch(normalized))


async def api_samples(request: Request) -> JSONResponse:
    return JSONResponse(analyze_batch(SAMPLE_REVIEWS))


async def api_samples_csv(request: Request) -> FileResponse:
    return FileResponse(
        SAMPLES_DIR / "product_reviews.csv",
        media_type="text/csv",
        filename="product_reviews.csv",
    )


async def api_export_csv(request: Request) -> Response:
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    rows = payload.get("results", [])
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "id",
        "product",
        "rating",
        "sentiment",
        "compound_score",
        "confidence_pct",
        "positive_pct",
        "neutral_pct",
        "negative_pct",
        "aspects",
        "text",
    ])
    for idx, r in enumerate(rows, start=1):
        probs = r.get("probabilities", {})
        aspects_str = "; ".join(
            f"{a.get('aspect')}: {a.get('sentiment')}" for a in r.get("aspects", [])
        )
        writer.writerow([
            r.get("id", idx),
            r.get("product", ""),
            r.get("rating", ""),
            r.get("sentiment", ""),
            r.get("compound", ""),
            r.get("confidence", ""),
            probs.get("positive", ""),
            probs.get("neutral", ""),
            probs.get("negative", ""),
            aspects_str,
            r.get("text", ""),
        ])

    return Response(
        content=output.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="sentiment_analysis_report.csv"'},
    )


routes = [
    Route("/", endpoint=index, methods=["GET"]),
    Route("/api/health", endpoint=health, methods=["GET"]),
    Route("/api/analyze", endpoint=api_analyze, methods=["POST"]),
    Route("/api/analyze/batch", endpoint=api_analyze_batch, methods=["POST"]),
    Route("/api/samples", endpoint=api_samples, methods=["GET"]),
    Route("/api/samples/csv", endpoint=api_samples_csv, methods=["GET"]),
    Route("/api/export", endpoint=api_export_csv, methods=["POST"]),
    Mount("/static", app=StaticFiles(directory=str(STATIC_DIR)), name="static"),
]

app = Starlette(debug=False, routes=routes)


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
