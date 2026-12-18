"""Loading and feature engineering for the TMDB 5000 dataset.

Each movie becomes one "tags" document built from its overview, genres, keywords,
top-billed cast and director. Multi-word names are joined ("Christopher Nolan" ->
"christophernolan") so TF-IDF treats a person as one token instead of matching
everyone called "Christopher".
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pandas as pd

TOP_CAST = 3


def _names(value: object, limit: int | None = None) -> list[str]:
    """Parse TMDB's JSON-like list columns: '[{"id": 28, "name": "Action"}, ...]'."""
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        items = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []
    names = [item["name"] for item in items if isinstance(item, dict) and "name" in item]
    return names[:limit] if limit else names


def _director(value: object) -> list[str]:
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        crew = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []
    return [m["name"] for m in crew if isinstance(m, dict) and m.get("job") == "Director"][:1]


def _squash(names: list[str]) -> list[str]:
    return [re.sub(r"\s+", "", n).lower() for n in names]


def load_tmdb(movies_csv: Path | str, credits_csv: Path | str) -> pd.DataFrame:
    """Merge the TMDB movies and credits files and build the text used for similarity."""
    movies = pd.read_csv(movies_csv)
    credits = pd.read_csv(credits_csv)
    credits = credits.rename(columns={"movie_id": "id"})
    if "title" in credits.columns:
        credits = credits.drop(columns=["title"])
    df = movies.merge(credits, on="id", how="left")

    df["genre_list"] = df["genres"].apply(_names)
    df["keyword_list"] = df["keywords"].apply(_names)
    df["cast_list"] = df["cast"].apply(lambda v: _names(v, TOP_CAST))
    df["director_list"] = df["crew"].apply(_director)
    df["overview"] = df["overview"].fillna("")
    df["year"] = pd.to_datetime(df["release_date"], errors="coerce").dt.year

    df["tags"] = df.apply(build_tags, axis=1)

    keep = ["id", "title", "overview", "genre_list", "cast_list", "director_list",
            "year", "vote_average", "vote_count", "popularity", "tags"]
    df = df[keep].dropna(subset=["title"]).drop_duplicates(subset=["id"]).reset_index(drop=True)
    df["year"] = df["year"].astype("Int64")
    return df


def build_tags(row: pd.Series) -> str:
    """Overview words + squashed genres, keywords, cast and director.

    The director and genres are repeated so that they weigh more than a single
    overview word: two films by the same director are usually closer matches than
    two films that both mention "city".
    """
    genres = _squash(row["genre_list"])
    keywords = _squash(row["keyword_list"])
    cast = _squash(row["cast_list"])
    director = _squash(row["director_list"])
    parts = [row["overview"].lower(), *genres, *genres, *keywords, *cast, *director, *director, *director]
    return " ".join(p for p in parts if p)
