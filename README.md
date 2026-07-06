# ArticleScout

**Predict which Hacker News articles will go viral — before they do.**

ArticleScout is a machine learning tool that analyzes article content and predicts its potential popularity. It extracts 50+ linguistic features inspired by classic writing books, trains a Random Forest model on real HN engagement data, and scores new articles in real time.

## How It Works

```
HN API → article content → feature extraction → ML model → popularity score + suggestions
```

1. **Collect** — fetch articles from Hacker News with their engagement scores
2. **Extract** — compute 50+ features: readability, sentiment, sentence rhythm, passive voice, sensory words, contrast density, and more
3. **Train** — a Random Forest regressor predicts log(score+1) from these features
4. **Score** — paste an article or a URL and get a popularity prediction + actionable writing tips

## Quick Start

```bash
pip install -r requirements.txt

# Scan the latest HN articles and rank by predicted popularity
python scan.py 30

# Score a specific article
python predict.py score url https://example.com/my-article

# Paste an article to score interactively
python predict.py score
```

## Web Dashboard

```bash
python serve.py 8080
# Open http://localhost:8080
```

The dashboard shows a live leaderboard of new HN articles ranked by predicted popularity, with writing suggestions for each.

## Auto-Pilot (Continuous Collection)

```bash
# Collect new data and retrain when thresholds are met
python autopilot.py

# Run as a daemon, collecting every N minutes
python autopilot.py loop 60

# Check stats
python autopilot.py status
```

The auto-pilot tracks data volume and automatically retrains the model at thresholds: 200, 300, 500, 800, 1200, 2000, 5000, 10000 articles.

## Features (50+)

### Title Features
- Length, word count, power words
- Sentiment, question format, number presence
- Starting patterns (How/Why/number)

### Readability & Structure
- Flesch Reading Ease, Coleman-Liau, Automated Readability Index
- Sentence/paragraph length distribution
- Short vs long sentence ratio

### Writing Craft (from classic writing books)
| Feature | Writing Principle | Source |
|---|---|---|
| Passive voice ratio | "Use active voice" | Strunk & White |
| Sensory word density | "Show don't tell" | Multiple |
| Digit density (specificity) | "Be specific, not abstract" | Zinsser |
| Contrast density | "Unexpectedness drives stickiness" | Heath - Made to Stick |
| Transition density | "Smooth flow keeps readers" | Style guides |
| Question density | "Questions create curiosity" | Copywriting |
| Short sentence ratio | "Vary sentence rhythm" | Multiple |
| Anecdotal opening | "Start with story" | Narrative writing |
| Pronoun ratio | "Write conversationally" | Multiple |
| Emphasis markers | "Highlight key points" | Typography |

### Emotion & Sentiment
- Per-sentence sentiment tracking
- Sentiment variance (emotional arc)
- Positive/negative sentence ratio
- First-sentence sentiment

## Project Structure

```
articlescout/
├── collect.py       # Incremental HN data collection
├── features.py      # 50+ feature extractors
├── predict.py       # Model training + scoring CLI
├── scan.py          # Rank new HN articles by predicted popularity
├── serve.py         # Web dashboard
├── autopilot.py     # Auto-collect + auto-retrain pipeline
├── data/
│   ├── dataset.json # Training data
│   ├── model.pkl    # Trained model
│   └── stats.json   # Collection/training stats
└── requirements.txt
```

## Model Performance

With 248 training samples, the model achieves R² = 0.01 (log-score). Predictions improve as more data is collected — the pipeline automatically retrains at each threshold milestone.

## Why Hacker News?

HN provides a clean signal: each article has a public score reflecting community engagement. The `topstories` and `newstories` APIs make it easy to collect a diverse range of articles with real popularity labels.

## Roadmap

- [ ] Additional data sources (Medium, Reddit, Substack)
- [ ] Fine-tuned transformer model for raw text scoring
- [ ] Browser extension for real-time writing feedback
- [ ] Historical prediction tracking (did we call it?)
- [ ] Multi-platform popularity prediction

## License

MIT
