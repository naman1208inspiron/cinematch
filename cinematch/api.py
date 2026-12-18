"""REST API for CineMatch.

Run:  uvicorn cinematch.api:app --reload
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from .recommender import MovieNotFound, Recommender

MODEL_PATH = Path(os.getenv("CINEMATCH_MODEL", "artifacts/model.joblib"))

_state: dict[str, Recommender] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if "model" not in _state:
        if not MODEL_PATH.exists():
            raise RuntimeError(f"Model not found at {MODEL_PATH}. Run: python scripts/build_index.py")
        _state["model"] = Recommender.load(MODEL_PATH)
    yield


app = FastAPI(
    title="CineMatch API",
    version="1.0.0",
    description="Content-based movie recommendations using TF-IDF and cosine similarity.",
    lifespan=lifespan,
)


def set_model(model: Recommender) -> None:
    """Used by tests and the Streamlit app to inject a model."""
    _state["model"] = model


def model() -> Recommender:
    return _state["model"]


class RecommendationOut(BaseModel):
    id: int
    title: str
    year: int | None
    genres: list[str]
    similarity: float
    rating: float
    score: float


class RecommendResponse(BaseModel):
    query: str
    matched_title: str
    count: int
    results: list[RecommendationOut]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "movies": model().size}


@app.get("/recommend", response_model=RecommendResponse)
def recommend(
    title: str = Query(..., min_length=1, description="Movie title, case-insensitive; close spellings are matched"),
    k: int = Query(10, ge=1, le=50),
    genre: str | None = Query(None, description="Only return films with this genre"),
    min_year: int | None = Query(None, ge=1870, le=2100),
    max_year: int | None = Query(None, ge=1870, le=2100),
) -> RecommendResponse:
    try:
        matched, recs = model().recommend(title, k=k, genre=genre, min_year=min_year, max_year=max_year)
    except MovieNotFound as e:
        raise HTTPException(status_code=404, detail={"message": str(e), "suggestions": e.suggestions})
    return RecommendResponse(query=title, matched_title=matched, count=len(recs),
                             results=[RecommendationOut(**asdict(r)) for r in recs])


@app.get("/movies/search")
def search(q: str = Query(..., min_length=1), limit: int = Query(5, ge=1, le=20)) -> dict:
    return {"query": q, "results": model().suggest(q, limit)}


@app.get("/movies/{movie_id}")
def movie(movie_id: int) -> dict:
    try:
        return model().movie(movie_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"No movie with id {movie_id}")


@app.get("/genres")
def genres() -> dict:
    return {"genres": model().genres()}
