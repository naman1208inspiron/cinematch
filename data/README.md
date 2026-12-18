# Data

CineMatch uses the **TMDB 5000 Movie Dataset** (4,803 films) from Kaggle:
https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata

Download it and place these two files in this folder:

```
data/tmdb_5000_movies.csv
data/tmdb_5000_credits.csv
```

They are git-ignored because of their size and licence. `data/sample/` holds a 16-film
sample in the same format, used by the tests and for a quick demo
(`python scripts/build_index.py --data data/sample`).
