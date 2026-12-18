# 🎬 CineMatch — Content-Based Movie Recommender

CineMatch recommends films similar to one you like by comparing **what the films are about**: plot, genres, keywords, lead cast and director. It uses **TF-IDF** vectors and **cosine similarity** (pandas + scikit-learn), and serves results through a **FastAPI REST API** and a **Streamlit** web app.

![Python](https://img.shields.io/badge/Python-3.11%2B-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-REST-009688) ![scikit--learn](https://img.shields.io/badge/scikit--learn-TF--IDF-orange) ![Tests](https://img.shields.io/badge/tests-pytest-green)

---

## Table of contents
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [REST API](#rest-api)
- [Streamlit app](#streamlit-app)
- [Design decisions](#design-decisions)
- [Project structure](#project-structure)
- [Testing](#testing)
- [Docker](#docker)
- [Limitations and next steps](#limitations-and-next-steps)

---

## How it works

```mermaid
flowchart LR
    A[TMDB movies.csv + credits.csv] --> B[Feature engineering<br/>overview + genres + keywords<br/>+ top 3 cast + director]
    B --> C[TF-IDF vectoriser<br/>1-2 grams, stop words removed]
    C --> D[(Sparse matrix<br/>saved with joblib)]
    D --> E[Cosine similarity<br/>for one query row]
    E --> F[Blend with weighted rating<br/>filter genre / year]
    F --> G[FastAPI /recommend]
    F --> H[Streamlit UI]
```

1. **Load and merge** the TMDB movies and credits files; parse the JSON-like `genres`, `keywords`, `cast` and `crew` columns.
2. **Build a "tags" document** per film: the overview, plus genres, keywords, the top 3 cast members and the director.
   - Names are squashed into single tokens (`Christopher Nolan` → `christophernolan`) so the model matches the *person*, not every "Christopher".
   - Genres are counted twice and the director three times, so they carry more weight than a single plot word.
3. **Vectorise** all documents with `TfidfVectorizer` (unigrams + bigrams, English stop words, sublinear TF, up to 20,000 features).
4. **Recommend:** for the chosen film, compute cosine similarity against every other film. TF-IDF rows are L2-normalised, so `linear_kernel` (a dot product) gives cosine similarity at lower cost.
5. **Rank:** final score = `0.85 × similarity + 0.15 × weighted rating`. The weighted rating uses the IMDb formula, so a close but obscure film with very few votes doesn't outrank an almost-as-close, well-rated one. The weight is configurable.
6. **Filter** by genre and release year, and return the top *k*.

## Quick start

```bash
git clone https://github.com/naman1208inspiron/cinematch.git
cd cinematch
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

**Get the data:** download the [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) and put `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` in `data/` (details in [data/README.md](data/README.md)).

```bash
python scripts/build_index.py                  # full dataset → artifacts/model.joblib
# or try it instantly with the bundled 16-film sample:
python scripts/build_index.py --data data/sample

uvicorn cinematch.api:app --reload             # API on http://localhost:8000 (docs at /docs)
streamlit run app/streamlit_app.py             # web app on http://localhost:8501
```

## REST API

Interactive docs (Swagger UI) are at `http://localhost:8000/docs`.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Status and number of indexed films |
| `GET` | `/recommend?title=&k=&genre=&min_year=&max_year=` | Top-*k* similar films (k: 1–50, default 10) |
| `GET` | `/movies/search?q=&limit=` | Title search for autocomplete |
| `GET` | `/movies/{id}` | Film details: overview, genres, cast, director, rating |
| `GET` | `/genres` | All genres in the index |

**Example**

```bash
curl "http://localhost:8000/recommend?title=interstellar&k=3"
```

```json
{
  "query": "interstellar",
  "matched_title": "Interstellar",
  "count": 3,
  "results": [
    {"id": 157336, "title": "...", "year": 2014, "genres": ["Science Fiction"],
     "similarity": 0.31, "rating": 7.6, "score": 0.38}
  ]
}
```

- Titles are case-insensitive, and close misspellings (`the dark knigt`) are matched with `difflib`.
- An unknown title returns **404** with suggestions: `{"detail": {"message": "...", "suggestions": ["Toy Story", ...]}}`.
- Invalid parameters return **422** (FastAPI validation).

## Streamlit app

Pick a film from the searchable dropdown, then use the sidebar to set the number of results, genre, year range, and the **similarity vs rating** slider. Each recommendation shows its match percentage, genres and rating.

## Design decisions

| Decision | Why |
|---|---|
| **TF-IDF over raw counts** | Down-weights words common to many films ("film", "story") and highlights distinctive ones ("wormhole", "heist"). |
| **Bigrams** | Keeps phrases like "time travel" and "serial killer" together. |
| **Squashed names, weighted director** | Treats people as single tokens and makes the director a strong signal, which matches how people pick films. |
| **`linear_kernel` on one row** | Normalised TF-IDF means the dot product is cosine similarity. Scoring one row is O(n) memory instead of an n×n matrix (~23M floats for 4,800 films). |
| **Weighted-rating blend** | Pure similarity can surface obscure, poorly rated films. A small rating component improves quality without overriding relevance. |
| **Precomputed index (joblib)** | The API loads a fitted model at startup and answers in milliseconds instead of refitting per request. |
| **Fuzzy title matching** | Users mistype titles; the API returns the closest match or suggestions instead of a bare error. |

## Project structure

```
cinematch/
├── cinematch/
│   ├── data.py            # TMDB loading, JSON column parsing, tag building
│   ├── recommender.py     # TF-IDF model, cosine similarity, ranking, filters, persistence
│   └── api.py             # FastAPI app
├── app/streamlit_app.py   # Web UI
├── scripts/
│   ├── build_index.py     # Fit and save the model
│   └── make_sample_data.py
├── data/
│   ├── README.md          # Where to get the dataset
│   └── sample/            # 16-film sample in TMDB format
├── tests/                 # pytest: data, recommender, API
├── Dockerfile
└── requirements*.txt
```

## Testing

```bash
pytest -q
```

22 tests cover JSON parsing and tag building, recommendation quality on the sample (same director and genre rank highest; music films cluster; space films recommend space films), fuzzy matching, suggestions, genre and year filters, score ordering, model save/load, and every API endpoint including 404 and 422 responses.

## Docker

```bash
docker build -t cinematch .
docker run -p 8000:8000 cinematch
```

The image builds the index from `data/tmdb_5000_*.csv` if present, otherwise from the bundled sample.

## Limitations and next steps

- **Content-based only:** it doesn't learn from user ratings. A hybrid with collaborative filtering (e.g. matrix factorisation on MovieLens) would capture taste beyond content.
- **Bag-of-words semantics:** TF-IDF doesn't know that "spaceship" and "starship" are related. Sentence embeddings (e.g. MiniLM) would capture meaning better.
- **Static index:** new films need a rebuild; an incremental update path would help.
- **Evaluation:** add offline metrics (precision@k against genre or user co-ratings) to tune weights objectively.

## License

MIT
