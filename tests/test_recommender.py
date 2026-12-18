import pytest

from cinematch.recommender import MovieNotFound, Recommender


def titles(recs):
    return [r.title for r in recs]


def test_same_director_and_genre_rank_high(model):
    _, recs = model.recommend("Inception", k=4)
    assert "Interstellar" in titles(recs)
    assert "Inception" not in titles(recs)


def test_space_films_recommend_space_films(model):
    _, recs = model.recommend("Gravity", k=3)
    assert {"The Martian", "Interstellar"} & set(titles(recs))


def test_music_films_cluster(model):
    _, recs = model.recommend("Whiplash", k=1)
    assert recs[0].title == "La La Land"


def test_case_insensitive_and_fuzzy_title(model):
    matched, _ = model.recommend("the dark knigt", k=3)
    assert matched == "The Dark Knight"


def test_unknown_title_gives_suggestions(model):
    with pytest.raises(MovieNotFound) as err:
        model.recommend("Toy", k=3)
    assert "Toy Story" in err.value.suggestions


def test_genre_and_year_filters(model):
    _, recs = model.recommend("Inception", k=10, genre="Animation")
    assert recs and all("Animation" in r.genres for r in recs)
    _, recs = model.recommend("Inception", k=10, min_year=2010)
    assert recs and all(r.year >= 2010 for r in recs)


def test_scores_sorted_and_bounded(model):
    _, recs = model.recommend("The Matrix", k=8)
    scores = [r.score for r in recs]
    assert scores == sorted(scores, reverse=True)
    assert all(0 <= r.similarity <= 1 for r in recs)


def test_k_validation(model):
    with pytest.raises(ValueError):
        model.recommend("Up", k=0)


def test_similarity_weight_validation():
    with pytest.raises(ValueError):
        Recommender(similarity_weight=1.5)


def test_save_and_load_roundtrip(model, tmp_path):
    path = tmp_path / "model.joblib"
    model.save(path)
    loaded = Recommender.load(path)
    assert titles(loaded.recommend("Up", k=3)[1]) == titles(model.recommend("Up", k=3)[1])


def test_unfitted_model_raises():
    with pytest.raises(RuntimeError):
        Recommender().recommend("Up")
