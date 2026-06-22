# 🎬 Movie Recommender System

A content-based movie recommendation web app built with Python and Streamlit. Pick any movie from the TMDB 5000 dataset and instantly get five similar recommendations — complete with posters fetched live from the TMDB API.

---

## Demo

![Movie Recommender Screenshot](screenshot.png)

> Select a movie → click **Recommend →** → get 5 recommendations with posters.

---

## How It Works

The recommender uses a **content-based filtering** approach:

1. **Dataset** — [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) from Kaggle.

2. **Preprocessing**
   - Dropped rows with missing values (`dropna`).
   - Extracted and combined text features from five columns into a single `tags` field:
     - `genres`
     - `keywords`
     - `overview`
     - `cast`
     - `crew`

3. **Vectorization** — Converted the `tags` text into numerical vectors using **CountVectorizer** (Bag of Words).

4. **Similarity** — Computed pairwise **cosine similarity** between all movie vectors. Movies with a higher cosine similarity score are considered more alike.

5. **Recommendation** — For a selected movie, the top 5 closest vectors (excluding itself) are returned as recommendations.

6. **Frontend** — Results are displayed in Streamlit with movie posters fetched from the [TMDB API](https://developer.themoviedb.org/).

---

## Tech Stack

| Layer | Tool |
|---|---|
| Language | Python 3.x |
| Web App | Streamlit |
| Data Processing | Pandas, NumPy |
| ML / NLP | Scikit-learn (CountVectorizer, cosine\_similarity) |
| Poster API | TMDB REST API |
| Serialization | Pickle |

---

## Project Structure

```
movie-recommender/
├── app.py                  # Streamlit frontend
├── movies_dict.pkl         # Preprocessed movie data (title, movie_id, tags)
├── similarity.pkl          # Precomputed cosine similarity matrix
├── movie-recommender.ipynb # Preprocessing & model notebook
└── README.md
```

---

## Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/jahanzeb-Ali/movie-recommender-system.git
cd movie-recommender
```

### 2. Install dependencies

```bash
pip install streamlit pandas scikit-learn requests
```

### 3. Generate the pickle files

Open and run `movie-recommender.ipynb` end-to-end. It will produce `movies_dict.pkl` and `similarity.pkl`.

> You'll need the TMDB 5000 dataset CSVs (`tmdb_5000_movies.csv` and `tmdb_5000_credits.csv`) in the same directory before running the notebook.

### 4. Run the app

```bash
streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Preprocessing Details

```python
# Columns used to build tags
tags = genres + keywords + overview + cast (top 3) + crew (director only)

# Vectorization
from sklearn.feature_extraction.text import CountVectorizer
cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(movies['tags']).toarray()

# Similarity matrix
from sklearn.metrics.pairwise import cosine_similarity
similarity = cosine_similarity(vectors)
```

---

## Acknowledgements

- [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) — Kaggle
- [TMDB API](https://developer.themoviedb.org/) — movie posters & metadata
