import streamlit as st
import pandas as pd
import pickle
import requests
import os

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.hero {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    border-radius: 16px;
    padding: 2.5rem 2rem;
    margin-bottom: 2rem;
    text-align: center;
}
.hero h1 { color: #fff; font-size: 2.4rem; font-weight: 700; }
.hero p  { color: #a8a8c0; font-size: 1rem; margin: 0; }

.stSelectbox > div { border-radius: 10px; }

div.stButton > button {
    background: linear-gradient(90deg, #e94560, #c62a47);
    color: #fff; border: none; border-radius: 10px;
    padding: 0.55rem 2.2rem; font-size: 1rem; font-weight: 600;
    cursor: pointer; transition: opacity .2s;
}
div.stButton > button:hover { opacity: .85; }

.movie-card {
    background: #1a1a2e; border-radius: 14px; overflow: hidden;
    transition: transform .25s, box-shadow .25s; height: 100%;
}
.movie-card:hover {
    transform: translateY(-6px);
    box-shadow: 0 12px 32px rgba(233,69,96,.35);
}
.movie-card img { width: 100%; display: block; border-radius: 14px 14px 0 0; }

.rank-badge {
    display: inline-block; background: #e94560; color: #fff;
    font-size: 0.7rem; font-weight: 700; border-radius: 50%;
    width: 22px; height: 22px; line-height: 22px;
    text-align: center; margin-right: 6px; flex-shrink: 0;
}
.title-row {
    display: flex; align-items: center;
    padding: 0.65rem 0.75rem 0.75rem; overflow: hidden;
}
.title-text {
    color: #f0f0f0; font-size: 0.85rem; font-weight: 600;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.section-label {
    color: #a8a8c0; font-size: 0.78rem; font-weight: 600;
    letter-spacing: 0.12em; text-transform: uppercase; margin-bottom: 1rem;
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ────────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def get_poster(movie_id: int) -> str:
    url = (
        f"https://api.themoviedb.org/3/movie/{movie_id}"
        "?api_key=f42887d0008ea1975c2cd590321ea32a&language=en-US"
    )
    headers = {
        "accept": "application/json",
        "Authorization": (
            "Bearer eyJhbGciOiJIUzI1NiJ9.eyJhdWQiOiJmNDI4ODdkMDAwOGVhMTk3NWMyY2Q1"
            "OTAzMjFlYTMyYSIsIm5iZiI6MTc4MjExNDY1Ny45NDU5OTk5LCJzdWIiOiI2YTM4ZTk2"
            "MWY1ZGU0MmNiZGM3ZDI0ZjIiLCJzY29wZXMiOlsiYXBpX3JlYWQiXSwidmVyc2lvbiI6MX0"
            ".t_DpnUjaf_ISKNBFuB43Ir3FkVzUryBlc5jhSayeTuY"
        ),
    }
    try:
        data = requests.get(url, headers=headers, timeout=8).json()
        path = data.get("poster_path", "")
        return f"https://image.tmdb.org/t/p/w500{path}" if path else ""
    except Exception:
        return ""


def recommend(movie: str, movies_df: pd.DataFrame, similarity):
    idx = movies_df[movies_df["title"] == movie].index[0]
    distances = similarity[idx]
    top5 = sorted(enumerate(distances), reverse=True, key=lambda x: x[1])[1:6]
    titles, posters = [], []
    for i, _ in top5:
        mid = movies_df.iloc[i]["movie_id"]
        titles.append(movies_df.iloc[i]["title"])
        posters.append(get_poster(mid))
    return titles, posters


@st.cache_resource(show_spinner=False)
def load_data():
    with open("movies_dict.pkl", "rb") as f:
        movies_list = pickle.load(f)
    return pd.DataFrame(movies_list)


def _download_file(url: str, local_path: str) -> None:
    """Stream-download url → local_path, verify size and unpickling.
    Deletes the file and raises on any failure."""
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()                         # catch 404 / 403 early

    expected_bytes = int(response.headers.get("Content-Length", 0))

    with open(local_path, "wb") as f:
        downloaded = 0
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
            downloaded += len(chunk)

    # ── Size check ────────────────────────────────────────────────────────────
    if expected_bytes and downloaded < expected_bytes:
        os.remove(local_path)
        raise IOError(
            f"Download incomplete: got {downloaded} bytes, "
            f"expected {expected_bytes} bytes."
        )

    # ── Integrity check — try unpickling before trusting the file ─────────────
    try:
        with open(local_path, "rb") as f:
            pickle.load(f)
    except Exception as e:
        os.remove(local_path)          # wipe corrupt file so next run retries
        raise IOError(f"Downloaded file is corrupt: {e}") from e


@st.cache_resource(show_spinner="Downloading similarity matrix…")
def load_similarity():
    url = (
        "https://huggingface.co/datasets/datascientis/ovie-recommender-data"
        "/resolve/main/similarity.pkl"
    )
    local_path = "similarity.pkl"

    # If a cached file exists, try loading it — re-download if corrupt
    if os.path.exists(local_path):
        try:
            with open(local_path, "rb") as f:
                return pickle.load(f)
        except Exception:
            st.warning("Cached similarity file is corrupt — re-downloading…")
            os.remove(local_path)

    # Fresh download with size + integrity verification
    try:
        _download_file(url, local_path)
    except Exception as e:
        st.error(f"Failed to download similarity matrix: {e}")
        st.stop()

    with open(local_path, "rb") as f:
        return pickle.load(f)



similarity   = load_similarity()
movies_df    = load_data()
movie_titles = movies_df["title"].values


# ── UI ─────────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="hero">
    <h1>🎬 Movie Recommender</h1>
    <p>Pick a film you love — we'll find five more you'll enjoy.</p>
</div>
""", unsafe_allow_html=True)

col_sel, col_btn = st.columns([4, 1], vertical_alignment="bottom")
with col_sel:
    selected_movie = st.selectbox("Choose a movie", movie_titles, label_visibility="collapsed")
with col_btn:
    go = st.button("Recommend →", use_container_width=True)

if go:
    with st.spinner("Finding your next favourite films…"):
        names, posters = recommend(selected_movie, movies_df, similarity)

    st.markdown('<p class="section-label">Top 5 Recommendations</p>', unsafe_allow_html=True)

    cols = st.columns(5, gap="medium")
    for rank, (col, title, poster) in enumerate(zip(cols, names, posters), start=1):
        with col:
            card_html = f"""
            <div class="movie-card">
                {'<img src="' + poster + '" alt="' + title + '">' if poster else ''}
                <div class="title-row">
                    <span class="rank-badge">{rank}</span>
                    <span class="title-text" title="{title}">{title}</span>
                </div>
            </div>
            """
            st.markdown(card_html, unsafe_allow_html=True)