# PulseLens — Customer Sentiment Analyzer

A full-stack web application for analyzing product reviews and classifying customer feedback as **Positive**, **Negative**, or **Neutral**, complete with token-level explainability, aspect-based sentiment extraction, batch CSV/text processing, and an interactive visual analytics dashboard.

## Features

- **Live Review Classifier**: Instant sentiment classification (`Positive`, `Negative`, `Neutral`) with confidence ring, `-1.0` to `+1.0` polarity spectrum, and 3-class probability breakdown.
- **Explainable Word-Level Highlights**: Inspect exact words, idioms, negators (`not`, `never`), intensifiers (`extremely`, `slightly`), and contrast markers (`but`, `however`) that drove the score.
- **Aspect-Based Sentiment Extraction**: Automatically detects product dimensions (**Product Quality**, **Value & Price**, **Shipping & Packaging**, **Performance & Reliability**, **Ease of Use**, **Customer Support**).
- **Visual Analytics Dashboard**:
  - KPI summary cards with average polarity score
  - SVG Sentiment Split Donut Chart
  - Polarity Score Distribution Histogram
  - Aspect Sentiment Breakdown Bars
  - Top Praise Drivers & Pain Points
- **Batch CSV / TXT Upload & Report Export**: Drag-and-drop CSV/TXT files, paste multiple reviews at once, filter/search the review feed, and export analyzed results as CSV.
- **Dark & Light Mode**: Polished Obsidian Dark default with one-click Light Editorial mode.

## Project Structure

- `app.py` — Starlette + Uvicorn backend serving the UI and REST API
- `sentiment_engine.py` — Pure-Python NLP sentiment engine (lexicon, negation, intensifiers, contrast weighting, aspect extraction)
- `sample_data.py` & `samples/product_reviews.csv` — Curated sample product reviews
- `static/` — Frontend HTML, CSS, and vanilla JS dashboard
- `tests/test_sentiment.py` — Unit and API integration tests

## Quick Start

Run the server:

```powershell
python app.py
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

Run tests:

```powershell
python -m unittest discover -s tests -v
```
