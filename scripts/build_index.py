"""Builds the recommender from the TMDB CSV files and saves it to artifacts/model.joblib.

Usage:
    python scripts/build_index.py                       # uses data/tmdb_5000_*.csv
    python scripts/build_index.py --data data/sample    # small bundled sample
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cinematch.data import load_tmdb  # noqa: E402
from cinematch.recommender import Recommender  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=str(ROOT / "data"), help="Folder with tmdb_5000_movies.csv and tmdb_5000_credits.csv")
    parser.add_argument("--out", default=str(ROOT / "artifacts" / "model.joblib"))
    parser.add_argument("--similarity-weight", type=float, default=0.85)
    args = parser.parse_args()

    data = Path(args.data)
    movies_csv, credits_csv = data / "tmdb_5000_movies.csv", data / "tmdb_5000_credits.csv"
    for f in (movies_csv, credits_csv):
        if not f.exists():
            sys.exit(f"Missing {f}. See data/README.md for how to download the TMDB 5000 dataset.")

    start = time.perf_counter()
    movies = load_tmdb(movies_csv, credits_csv)
    model = Recommender(similarity_weight=args.similarity_weight).fit(movies)
    model.save(args.out)
    elapsed = time.perf_counter() - start
    print(f"Indexed {model.size} movies, vocabulary {len(model.vectorizer.vocabulary_)} terms, "
          f"in {elapsed:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
