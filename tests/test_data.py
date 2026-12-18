from cinematch.data import _director, _names, build_tags


def test_parses_tmdb_list_columns():
    assert _names('[{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}]') == ["Action", "Adventure"]
    assert _names("not a list") == []
    assert _names(None) == []


def test_extracts_director_only():
    crew = '[{"name": "A", "job": "Producer"}, {"name": "Christopher Nolan", "job": "Director"}]'
    assert _director(crew) == ["Christopher Nolan"]


def test_tags_squash_names_and_weight_director(movies):
    tags = movies.loc[movies["title"] == "Inception", "tags"].iloc[0]
    assert "leonardodicaprio" in tags
    assert tags.count("christophernolan") == 3
    assert "sciencefiction" in tags


def test_build_tags_handles_empty_lists():
    row = {"overview": "", "genre_list": [], "keyword_list": [], "cast_list": [], "director_list": []}
    assert build_tags(row) == ""


def test_loader_shape(movies):
    assert len(movies) == 16
    assert {"id", "title", "tags", "year", "genre_list"}.issubset(movies.columns)
