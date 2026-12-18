"""Streamlit UI for CineMatch.  Run: streamlit run app/streamlit_app.py"""
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cinematch.recommender import MovieNotFound, Recommender  # noqa: E402

MODEL_PATH = Path(os.getenv("CINEMATCH_MODEL", ROOT / "artifacts" / "model.joblib"))

st.set_page_config(page_title="CineMatch", page_icon="🎬", layout="wide")


@st.cache_resource
def load_model() -> Recommender:
    return Recommender.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error(f"Model not found at {MODEL_PATH}. Run `python scripts/build_index.py` first.")
    st.stop()

model = load_model()
titles = sorted(model.movies["title"].tolist())

st.title("🎬 CineMatch")
st.caption(f"Content-based recommendations across {model.size:,} films · TF-IDF + cosine similarity")

with st.sidebar:
    st.header("Filters")
    k = st.slider("Number of recommendations", 5, 30, 10)
    genre = st.selectbox("Genre", ["Any"] + model.genres())
    years = st.slider("Release year", 1900, 2030, (1900, 2030))
    weight = st.slider("Similarity vs rating", 0.5, 1.0, model.similarity_weight, 0.05,
                       help="1.0 ranks only by content similarity; lower values favour well-rated films")

title = st.selectbox("Pick a movie you like", titles, index=None, placeholder="Start typing a title…")

if title:
    model.similarity_weight = weight
    try:
        matched, recs = model.recommend(title, k=k, genre=None if genre == "Any" else genre,
                                        min_year=years[0], max_year=years[1])
    except MovieNotFound as e:
        st.warning(f"{e}. Did you mean: {', '.join(e.suggestions) or 'no close matches'}?")
        st.stop()

    info = model.movie(int(model.movies.loc[model.find(matched), "id"]))
    st.subheader(f"Because you liked {matched} ({info['year']})")
    st.write(info["overview"])

    if not recs:
        st.info("No films match these filters.")
    for i, r in enumerate(recs, start=1):
        with st.container(border=True):
            c1, c2 = st.columns([4, 1])
            c1.markdown(f"**{i}. {r.title}** ({r.year or 'n/a'}) · {', '.join(r.genres)}")
            c2.metric("Match", f"{r.similarity:.0%}", help=f"Rating {r.rating}/10 · score {r.score}")
