"""TF-IDF + cosine similarity recommender with popularity-aware ranking."""
from __future__ import annotations

import difflib
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


@dataclass(frozen=True)
class Recommendation:
    id: int
    title: str
    year: int | None
    genres: list[str]
    similarity: float
    rating: float
    score: float


class MovieNotFound(LookupError):
    def __init__(self, title: str, suggestions: list[str]):
        super().__init__(f"No movie titled '{title}'")
        self.title = title
        self.suggestions = suggestions


class Recommender:
    """Content-based recommender.

    * Each movie's tags are vectorised with TF-IDF (unigrams + bigrams, English stop
      words removed, sublinear term frequency).
    * TF-IDF rows are L2-normalised, so the dot product (``linear_kernel``) equals
      cosine similarity and is cheaper to compute.
    * Similarity is computed for one query row at a time (O(n) memory), instead of
      materialising the full n x n matrix.
    * Final score blends similarity with an IMDb-style weighted rating, so a close but
      obscure 3/10 film does not outrank an almost-as-close, well-rated one.
    """

    def __init__(self, similarity_weight: float = 0.85, max_features: int = 20000):
        if not 0.0 <= similarity_weight <= 1.0:
            raise ValueError("similarity_weight must be between 0 and 1")
        self.similarity_weight = similarity_weight
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
            max_features=max_features,
            sublinear_tf=True,
        )
        self.movies: pd.DataFrame | None = None
        self.matrix: csr_matrix | None = None
        self._title_index: dict[str, int] = {}

    # ------------------------------------------------------------------ fitting
    def fit(self, movies: pd.DataFrame) -> "Recommender":
        movies = movies.reset_index(drop=True).copy()
        self.matrix = self.vectorizer.fit_transform(movies["tags"])
        movies["weighted_rating"] = self._weighted_rating(movies)
        self.movies = movies
        # On duplicate titles keep the most voted film (e.g. remakes).
        order = movies.sort_values("vote_count", ascending=True).index
        self._title_index = {movies.at[i, "title"].lower(): int(i) for i in order}
        return self

    @staticmethod
    def _weighted_rating(df: pd.DataFrame) -> pd.Series:
        """IMDb formula: v/(v+m)*R + m/(v+m)*C, scaled to 0..1."""
        votes = df["vote_count"].fillna(0).astype(float)
        rating = df["vote_average"].fillna(0).astype(float)
        mean = rating.mean() if len(rating) else 0.0
        min_votes = votes.quantile(0.60) if len(votes) else 0.0
        wr = votes / (votes + min_votes + 1e-9) * rating + min_votes / (votes + min_votes + 1e-9) * mean
        return (wr / 10.0).clip(0, 1)

    # ------------------------------------------------------------------ querying
    @property
    def size(self) -> int:
        return 0 if self.movies is None else len(self.movies)

    def find(self, title: str) -> int:
        self._check_fitted()
        key = title.strip().lower()
        if key in self._title_index:
            return self._title_index[key]
        close = difflib.get_close_matches(key, self._title_index.keys(), n=1, cutoff=0.85)
        if close:
            return self._title_index[close[0]]
        raise MovieNotFound(title, self.suggest(title))

    def suggest(self, query: str, limit: int = 5) -> list[str]:
        self._check_fitted()
        q = query.strip().lower()
        if not q:
            return []
        titles = self.movies["title"]
        contains = titles[titles.str.lower().str.contains(q, regex=False)]
        ranked = contains.reindex(self.movies.loc[contains.index, "popularity"].sort_values(ascending=False).index)
        results = list(ranked.head(limit))
        if len(results) < limit:
            for t in difflib.get_close_matches(q, self._title_index.keys(), n=limit, cutoff=0.6):
                title = self.movies.at[self._title_index[t], "title"]
                if title not in results:
                    results.append(title)
        return results[:limit]

    def recommend(self, title: str, k: int = 10, genre: str | None = None,
                  min_year: int | None = None, max_year: int | None = None) -> tuple[str, list[Recommendation]]:
        """Return the matched title and the top-k most similar films."""
        self._check_fitted()
        if k < 1:
            raise ValueError("k must be at least 1")
        idx = self.find(title)
        sims = linear_kernel(self.matrix[idx], self.matrix).ravel()

        df = self.movies
        mask = np.ones(len(df), dtype=bool)
        mask[idx] = False
        if genre:
            g = genre.strip().lower()
            mask &= df["genre_list"].apply(lambda gs: any(x.lower() == g for x in gs)).to_numpy()
        if min_year is not None:
            mask &= (df["year"].fillna(0) >= min_year).to_numpy()
        if max_year is not None:
            mask &= (df["year"].fillna(9999) <= max_year).to_numpy()

        rating = df["weighted_rating"].to_numpy()
        w = self.similarity_weight
        scores = np.where(mask, w * sims + (1 - w) * rating, -np.inf)

        top = np.argsort(-scores)[:k]
        results = [
            Recommendation(
                id=int(df.at[i, "id"]),
                title=str(df.at[i, "title"]),
                year=None if pd.isna(df.at[i, "year"]) else int(df.at[i, "year"]),
                genres=list(df.at[i, "genre_list"]),
                similarity=round(float(sims[i]), 4),
                rating=float(df.at[i, "vote_average"]),
                score=round(float(scores[i]), 4),
            )
            for i in top if np.isfinite(scores[i])
        ]
        return str(df.at[idx, "title"]), results

    def movie(self, movie_id: int) -> dict:
        self._check_fitted()
        rows = self.movies[self.movies["id"] == movie_id]
        if rows.empty:
            raise KeyError(movie_id)
        r = rows.iloc[0]
        return {
            "id": int(r["id"]),
            "title": r["title"],
            "year": None if pd.isna(r["year"]) else int(r["year"]),
            "overview": r["overview"],
            "genres": list(r["genre_list"]),
            "cast": list(r["cast_list"]),
            "director": r["director_list"][0] if r["director_list"] else None,
            "rating": float(r["vote_average"]),
            "votes": int(r["vote_count"]),
        }

    def genres(self) -> list[str]:
        self._check_fitted()
        return sorted({g for gs in self.movies["genre_list"] for g in gs})

    # ------------------------------------------------------------------ persistence
    def save(self, path: Path | str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path: Path | str) -> "Recommender":
        model = joblib.load(path)
        if not isinstance(model, Recommender):
            raise TypeError(f"{path} does not contain a Recommender")
        return model

    def _check_fitted(self) -> None:
        if self.movies is None or self.matrix is None:
            raise RuntimeError("Recommender is not fitted; call fit() or load()")
