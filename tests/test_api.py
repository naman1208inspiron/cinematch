import pytest
from fastapi.testclient import TestClient

from cinematch import api


@pytest.fixture()
def client(model):
    api.set_model(model)
    with TestClient(api.app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "movies": 16}


def test_recommend(client):
    res = client.get("/recommend", params={"title": "Interstellar", "k": 3})
    assert res.status_code == 200
    body = res.json()
    assert body["matched_title"] == "Interstellar"
    assert body["count"] == 3
    assert {"title", "similarity", "score", "genres"} <= body["results"][0].keys()


def test_recommend_unknown_title_404_with_suggestions(client):
    res = client.get("/recommend", params={"title": "Toy"})
    assert res.status_code == 404
    assert "Toy Story" in res.json()["detail"]["suggestions"]


def test_recommend_validates_k(client):
    assert client.get("/recommend", params={"title": "Up", "k": 0}).status_code == 422


def test_search_and_movie_details(client):
    assert "The Martian" in client.get("/movies/search", params={"q": "mart"}).json()["results"]
    movie = client.get("/movies/1").json()
    assert movie["title"] == "Inception" and movie["director"] == "Christopher Nolan"
    assert client.get("/movies/999").status_code == 404


def test_genres(client):
    assert "Science Fiction" in client.get("/genres").json()["genres"]
