import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cinematch.data import load_tmdb  # noqa: E402
from cinematch.recommender import Recommender  # noqa: E402

SAMPLE = ROOT / "data" / "sample"


@pytest.fixture(scope="session")
def movies():
    return load_tmdb(SAMPLE / "tmdb_5000_movies.csv", SAMPLE / "tmdb_5000_credits.csv")


@pytest.fixture(scope="session")
def model(movies):
    return Recommender().fit(movies)
