# 🔍 PulseLens — Customer Sentiment Analyzer

<p align="center">
  <strong>Turn customer feedback into meaningful insights.</strong>
</p>

<p align="center">
  A Python-powered sentiment analysis platform that transforms customer reviews into actionable insights through explainable NLP and interactive visualizations.
</p>

---

## ✨ Overview

**PulseLens** is a full-stack web application designed to analyze customer reviews and understand how people feel about products and services.

It classifies feedback into **Positive, Negative, and Neutral** categories while providing word-level explanations, aspect-based sentiment analysis, and an interactive analytics dashboard.

Whether you're analyzing a single review or thousands of customer responses, PulseLens helps uncover customer satisfaction trends, strengths, and areas that need improvement.

## 🚀 Features

- **Real-Time Sentiment Analysis** — Classifies reviews into Positive, Negative, or Neutral categories.
- **Explainable NLP** — Highlights words and phrases influencing sentiment, including negations, intensifiers, and contrast markers.
- **Aspect-Based Analysis** — Identifies sentiment across product quality, pricing, shipping, performance, usability, and customer support.
- **Interactive Dashboard** — Visualizes sentiment distribution, polarity scores, customer feedback trends, and key insights.
- **Batch Processing** — Upload CSV/TXT files or analyze multiple reviews together.
- **CSV Export** — Export analyzed customer feedback for further analysis.
- **Polarity Scoring** — Measures sentiment on a scale from -1.0 to +1.0.
- **Dark & Light Themes** — Switch between two dashboard themes.

## 📊 Dashboard Highlights

- Sentiment distribution overview
- Average polarity score
- Sentiment confidence breakdown
- Polarity distribution histogram
- Aspect-wise sentiment analysis
- Top customer praise drivers
- Common customer pain points

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core application and NLP logic |
| Starlette | Backend framework and REST API |
| Uvicorn | ASGI server |
| HTML | Frontend structure |
| CSS | Styling and responsive interface |
| JavaScript | Interactive dashboard |
| CSV / TXT | Review data processing |

## 📁 Project Structure

```text
Customer-Sentiment-Analyzer/
│
├── app.py                  # Backend application and REST API
├── sentiment_engine.py     # Sentiment analysis and NLP engine
├── sample_data.py          # Sample review data
│
├── samples/
│   └── product_reviews.csv # Sample product reviews
│
├── static/                 # Frontend assets
│
├── tests/
│   └── test_sentiment.py   # Unit and API integration tests
│
└── README.md
```

## ⚙️ Getting Started

Follow these steps to run PulseLens locally.

### 1. Clone the Repository

```bash
git clone https://github.com/Happiestsad/Customer-Sentiment-Analyzer.git
```

### 2. Navigate to the Project

```bash
cd Customer-Sentiment-Analyzer
```

### 3. Install Dependencies

Install the required Python packages:

```bash
pip install starlette uvicorn
```

If additional dependencies are required by your environment, install those as well.

### 4. Run the Application

```bash
python app.py
```

### 5. Open in Your Browser

Visit:

```text
http://127.0.0.1:8000
```

You're ready to analyze customer feedback!

## 🧪 Running Tests

Run the test suite using:

```bash
python -m unittest discover -s tests -v
```

## 💡 Use Cases

- Understanding customer satisfaction
- Analyzing product reviews
- Identifying recurring customer complaints
- Evaluating product strengths and weaknesses
- Monitoring customer feedback at scale
- Supporting data-driven business decisions

## 🔮 Future Improvements

- Integration with transformer-based sentiment models
- Multi-language sentiment analysis
- Real-time review monitoring
- Advanced emotion detection
- Automated sentiment trend reports
- Database integration for historical analysis

## 🤝 Contributing

Contributions, suggestions, and bug reports are welcome!

1. Fork this repository.
2. Create a new branch.
3. Make your changes.
4. Submit a pull request.

---
<div style="display:flex; gap:10px; flex-wrap: wrap;">
  <img src="assets/1.png" alt="Home Screen" width="400"/>
</div>

---
<p align="center">
  <strong>PulseLens</strong> — Turning customer voices into actionable insights. 💙
</p>
