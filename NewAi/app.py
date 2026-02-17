"""
🎬 Movie Recommendation System
================================
Aplicación web interactiva para recomendación de películas
usando técnicas de Machine Learning.

Autor: Bautista
Tecnicatura en IA & Lic. en Informática
"""

import sys
import os

# Agregar el directorio raíz al path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd

from src.data_loader import (
    load_movies,
    load_ratings,
    get_movie_stats,
    get_dataset_summary,
)
from src.recommender import (
    ContentBasedRecommender,
    CollaborativeRecommender,
    HybridRecommender,
    search_movies,
    get_popular_movies,
    get_genre_recommendations,
)
from src.utils import (
    create_rating_distribution,
    create_genre_chart,
    create_ratings_over_time,
    create_top_movies_chart,
    format_movie_card,
    get_all_genres,
)
from src.tmdb import get_poster_html, get_poster_url


# ============================================================
# Configuración de la página
# ============================================================
st.set_page_config(
    page_title="🎬 Movie Recommender AI",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# Estilos personalizados — Paleta monocromática profesional
# ============================================================
st.markdown("""
<style>
    /* === Tipografía general === */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* === Header principal === */
    .main-header {
        font-size: 2.8rem;
        font-weight: 700;
        color: #111111;
        text-align: center;
        margin-bottom: 0.2rem;
        letter-spacing: -0.03em;
    }
    .sub-header {
        text-align: center;
        color: #888888;
        font-size: 1.05rem;
        font-weight: 300;
        margin-bottom: 2.5rem;
        letter-spacing: 0.02em;
    }

    /* === Sidebar === */
    section[data-testid="stSidebar"] {
        background-color: #fafafa;
        border-right: 1px solid #e8e8e8;
    }
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #333333;
        font-weight: 600;
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }

    /* === Tabs === */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0;
        border-bottom: 2px solid #e8e8e8;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 0.75rem 1.5rem;
        font-weight: 500;
        color: #999999;
        border-bottom: 2px solid transparent;
        transition: all 0.2s ease;
    }
    .stTabs [aria-selected="true"] {
        color: #111111 !important;
        border-bottom: 2px solid #111111 !important;
    }

    /* === Métricas === */
    [data-testid="stMetric"] {
        background: #fafafa;
        border: 1px solid #eeeeee;
        border-radius: 8px;
        padding: 1rem;
    }
    [data-testid="stMetricValue"] {
        color: #111111;
        font-weight: 700;
    }
    [data-testid="stMetricLabel"] {
        color: #777777;
        font-weight: 400;
        text-transform: uppercase;
        font-size: 0.75rem;
        letter-spacing: 0.05em;
    }

    /* === Botones === */
    .stButton > button {
        background-color: #111111;
        color: #ffffff;
        border: none;
        border-radius: 6px;
        font-weight: 500;
        padding: 0.6rem 1.5rem;
        transition: all 0.2s ease;
        letter-spacing: 0.02em;
    }
    .stButton > button:hover {
        background-color: #333333;
        color: #ffffff;
    }

    /* === Expanders === */
    .streamlit-expanderHeader {
        font-weight: 500;
        color: #222222;
    }

    /* === Dividers === */
    hr {
        border-color: #eeeeee;
    }

    .rec-card {
        border: 1px solid #e8e8e8;
        border-radius: 8px;
        padding: 1.2rem 1.5rem;
        margin: 0.5rem 0;
        background: #fafafa;
        transition: all 0.2s ease;
        display: flex;
        align-items: center;
        gap: 1.2rem;
    }
    .rec-card:hover {
        border-color: #cccccc;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    }
    .rec-poster {
        flex-shrink: 0;
    }
    .rec-info {
        flex: 1;
    }
    .rec-rank {
        font-size: 1.6rem;
        font-weight: 700;
        color: #cccccc;
        line-height: 1;
        flex-shrink: 0;
        min-width: 2.5rem;
    }
    .rec-title {
        font-weight: 600;
        color: #111111;
        font-size: 1rem;
    }
    .rec-genre {
        color: #999999;
        font-size: 0.85rem;
    }
    .rec-score {
        font-weight: 600;
        color: #333333;
        font-size: 0.95rem;
    }

    /* === Progress bars === */
    .stProgress > div > div {
        background-color: #333333 !important;
    }

    /* === Inputs === */
    .stTextInput > div > div > input {
        border: 1px solid #dddddd;
        border-radius: 6px;
    }
    .stTextInput > div > div > input:focus {
        border-color: #111111;
        box-shadow: 0 0 0 1px #111111;
    }

    /* === Selectbox === */
    .stSelectbox > div > div {
        border-radius: 6px;
    }

    /* === Info/Warning/Success boxes === */
    .stSuccess {
        background-color: #f0f0f0;
        color: #333333;
        border-left-color: #333333;
    }

    /* === Badge de tag === */
    .genre-tag {
        display: inline-block;
        padding: 0.15rem 0.6rem;
        border-radius: 999px;
        background: #f0f0f0;
        color: #555555;
        font-size: 0.8rem;
        font-weight: 400;
        margin: 0.1rem 0.15rem;
        border: 1px solid #e0e0e0;
    }

    /* === Ranking medals === */
    .rank-item {
        padding: 0.6rem 0;
        border-bottom: 1px solid #f0f0f0;
        display: flex;
        align-items: center;
        gap: 0.8rem;
    }
    .rank-poster {
        flex-shrink: 0;
    }
    .rank-info {
        flex: 1;
    }
    .rank-pos {
        font-weight: 700;
        color: #bbbbbb;
        font-size: 0.9rem;
        min-width: 2rem;
        display: inline-block;
        flex-shrink: 0;
    }
    .rank-pos-top {
        color: #111111;
    }

    /* === Footer === */
    .footer-text {
        text-align: center;
        color: #aaaaaa;
        font-size: 0.8rem;
        margin-top: 3rem;
        padding: 1.5rem 0;
        border-top: 1px solid #eeeeee;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# Cache de datos y modelos
# ============================================================
@st.cache_data(show_spinner="📥 Cargando dataset...")
def load_data():
    """Carga y cachea los datos."""
    movies = load_movies()
    ratings = load_ratings()
    return movies, ratings


@st.cache_resource(show_spinner="🧠 Entrenando modelos de IA...")
def build_models(_movies, _ratings):
    """Construye y cachea los modelos de recomendación."""
    content_rec = ContentBasedRecommender(_movies)
    collab_rec = CollaborativeRecommender(_ratings)
    hybrid_rec = HybridRecommender(content_rec, collab_rec)
    return content_rec, collab_rec, hybrid_rec


# ============================================================
# Cargar datos
# ============================================================
try:
    movies, ratings = load_data()
    movie_stats = get_movie_stats(movies, ratings)
    content_rec, collab_rec, hybrid_rec = build_models(movies, ratings)
    data_loaded = True
except Exception as e:
    st.error(f"❌ Error cargando datos: {e}")
    st.info("💡 Ejecuta primero: `python data/download_data.py`")
    data_loaded = False


# ============================================================
# Header principal
# ============================================================
st.markdown('<h1 class="main-header">Movie Recommender</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Intelligent Film Recommendation System — powered by Machine Learning</p>',
    unsafe_allow_html=True
)

if not data_loaded:
    st.stop()


# ============================================================
# Sidebar
# ============================================================
with st.sidebar:
    st.markdown("""<div style='text-align:center; padding: 1rem 0 0.5rem 0;'>
        <span style='font-size: 2.2rem;'>◉</span><br>
        <span style='font-size: 0.85rem; font-weight: 600; letter-spacing: 0.1em; color: #333;'>MOVIE REC</span>
    </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### DATASET")

    # Métricas del dataset
    summary = get_dataset_summary(movies, ratings)
    st.metric("Películas", f"{summary['total_movies']:,}")
    st.metric("Ratings", f"{summary['total_ratings']:,}")
    st.metric("Usuarios", f"{summary['total_users']:,}")
    st.metric("Rating Promedio", summary["avg_rating_global"])

    st.markdown("---")
    st.markdown("### ALGORITMOS")
    st.markdown("""
    `Content-Based` TF-IDF + Cosine Similarity  
    `Collaborative` SVD + User Similarity  
    `Hybrid` Weighted Combination
    """)

    st.markdown("---")
    st.markdown(
        '<p class="footer-text">Built with Python · Scikit-learn · Streamlit</p>',
        unsafe_allow_html=True,
    )


# ============================================================
# Tabs principales
# ============================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Search",
    "Recommendations",
    "Rankings",
    "Analytics",
    "About",
])


# ============================================================
# TAB 1: Buscar Películas
# ============================================================
with tab1:
    st.markdown("### Search Films")
    st.markdown("Find a movie and discover similar titles based on content analysis.")

    col1, col2 = st.columns([3, 1])
    with col1:
        search_query = st.text_input(
            "Movie title:",
            placeholder="e.g. Toy Story, Matrix, Star Wars...",
        )
    with col2:
        n_results = st.number_input("Max results", min_value=5, max_value=30, value=10)

    if search_query:
        results = search_movies(movies, search_query, n=n_results)

        if results.empty:
            st.warning("No movies found with that name.")
        else:
            st.caption(f"{len(results)} results")

            for _, movie in results.iterrows():
                with st.expander(f"{movie['title']}"):
                    col_poster, col_info, col_action = st.columns([1, 3, 1])

                    with col_poster:
                        yr = int(movie['year']) if pd.notna(movie.get('year')) else None
                        st.markdown(
                            get_poster_html(movie['title'], yr, width=100),
                            unsafe_allow_html=True,
                        )

                    with col_info:
                        # Genre tags
                        genre_tags = "".join(
                            f'<span class="genre-tag">{g.strip()}</span>'
                            for g in movie["genres"].split("|")
                            if g != "(no genres listed)"
                        )
                        st.markdown(genre_tags, unsafe_allow_html=True)

                        if pd.notna(movie.get("year")):
                            st.caption(f"Year: {int(movie['year'])}")

                        # Stats
                        stats = movie_stats[
                            movie_stats["movieId"] == movie["movieId"]
                        ]
                        if not stats.empty and stats.iloc[0]["num_ratings"] > 0:
                            stat = stats.iloc[0]
                            st.markdown(
                                f"**{stat['avg_rating']:.1f}** / 5.0 "
                                f"· {stat['num_ratings']} ratings"
                            )

                    with col_action:
                        if st.button(
                            "Find similar →",
                            key=f"sim_{movie['movieId']}",
                        ):
                            st.session_state["selected_movie"] = movie["movieId"]
                            st.session_state["selected_title"] = movie["title"]

            # Mostrar películas similares
            if "selected_movie" in st.session_state:
                st.markdown("---")
                st.markdown(
                    f"### Similar to *{st.session_state['selected_title']}*"
                )

                similar = content_rec.get_similar_movies(
                    st.session_state["selected_movie"], n=10
                )

                if similar.empty:
                    st.info("No similar movies found.")
                else:
                    for i, (_, rec) in enumerate(similar.iterrows()):
                        yr = int(rec['year']) if pd.notna(rec.get('year')) else None
                        poster = get_poster_html(rec['title'], yr, width=50)
                        col1, col2, col3, col4 = st.columns([0.5, 4, 2, 1])
                        with col1:
                            st.markdown(poster, unsafe_allow_html=True)
                        with col2:
                            st.markdown(f"**{i+1}.** {rec['title']}")
                        with col3:
                            genre_tags = "".join(
                                f'<span class="genre-tag">{g.strip()}</span>'
                                for g in rec["genres"].split("|")
                            )
                            st.markdown(genre_tags, unsafe_allow_html=True)
                        with col4:
                            st.progress(
                                float(rec["similarity_score"]),
                                text=f"{rec['similarity_score']:.0%}",
                            )


# ============================================================
# TAB 2: Recomendaciones Personalizadas
# ============================================================
with tab2:
    st.markdown("### Personalized Recommendations")
    st.markdown(
        "Select a user and a recommendation algorithm to generate suggestions."
    )

    method = st.radio(
        "Algorithm:",
        ["Content-Based", "Collaborative", "Hybrid"],
        horizontal=True,
    )

    col_user, col_n = st.columns([2, 1])
    with col_user:
        user_ids = sorted(ratings["userId"].unique())
        selected_user = st.selectbox(
            "User ID:",
            user_ids,
            index=0,
        )
    with col_n:
        n_recs = st.slider("Number of recommendations", 5, 20, 10)

    # Mostrar historial del usuario
    with st.expander("View user watch history"):
        user_history = ratings[ratings["userId"] == selected_user].merge(
            movies[["movieId", "title", "genres"]], on="movieId"
        )
        user_history = user_history.sort_values("rating", ascending=False)
        st.dataframe(
            user_history[["title", "genres", "rating"]].head(20),
            width="stretch",
            hide_index=True,
        )

    if st.button("Generate Recommendations", type="primary", width="stretch"):
        with st.spinner("Computing recommendations..."):
            if "Content-Based" in method:
                user_rats = ratings[ratings["userId"] == selected_user]
                recs = content_rec.recommend_for_user(user_rats, movie_stats, n=n_recs)
                score_col = "weighted_score"
                score_label = "Score"
            elif "Collaborative" in method:
                recs = collab_rec.recommend_for_user(
                    selected_user, movies, n=n_recs
                )
                score_col = "predicted_rating"
                score_label = "Predicted"
            else:
                recs = hybrid_rec.recommend(
                    selected_user, movies, ratings, n=n_recs
                )
                score_col = "hybrid_score"
                score_label = "Hybrid"

        if recs.empty:
            st.warning("Could not generate recommendations for this user.")
        else:
            st.caption(f"{len(recs)} recommendations generated")

            for i, (_, rec) in enumerate(recs.iterrows()):
                yr = int(rec['year']) if 'year' in rec.index and pd.notna(rec.get('year')) else None
                poster = get_poster_html(rec.get('title', ''), yr, width=70)
                st.markdown(
                    f'<div class="rec-card">'
                    f'<span class="rec-rank">{str(i+1).zfill(2)}</span>'
                    f'<div class="rec-poster">{poster}</div>'
                    f'<div class="rec-info">'
                    f'<span class="rec-title">{rec["title"]}</span><br>'
                    f'<span class="rec-genre">{rec.get("genres", "").replace("|", " · ")}</span>'
                    + (
                        f' &nbsp;—&nbsp; <span class="rec-score">{score_label}: {rec[score_col]:.2f}</span>'
                        if score_col in rec.index and pd.notna(rec[score_col])
                        else ""
                    )
                    + f'</div></div>',
                    unsafe_allow_html=True,
                )


# ============================================================
# TAB 3: Rankings
# ============================================================
with tab3:
    st.markdown("### Rankings")

    rank_col1, rank_col2 = st.columns(2)

    with rank_col1:
        st.markdown("#### Most Popular")
        min_votes = st.slider(
            "Minimum ratings:", 10, 200, 50, key="pop_votes"
        )
        popular = get_popular_movies(movies, ratings, n=15, min_ratings=min_votes)

        if not popular.empty:
            for i, (_, movie) in enumerate(popular.iterrows()):
                pos_class = "rank-pos rank-pos-top" if i < 3 else "rank-pos"
                poster = get_poster_html(movie['title'], width=40, border_radius=4)
                st.markdown(
                    f'<div class="rank-item">'
                    f'<span class="{pos_class}">{str(i+1).zfill(2)}</span>'
                    f'<div class="rank-poster">{poster}</div>'
                    f'<div class="rank-info">'
                    f'<strong>{movie["title"]}</strong><br>'
                    f'<span style="color:#999; font-size:0.85rem;">{movie["avg_rating"]:.1f} '
                    f'· {movie["num_ratings"]} ratings</span>'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )

    with rank_col2:
        st.markdown("#### Top by Genre")
        all_genres = get_all_genres(movies)
        selected_genre = st.selectbox("Genre:", all_genres)

        if selected_genre:
            genre_top = get_genre_recommendations(
                movies, ratings, selected_genre, n=15, min_ratings=10
            )

            if not genre_top.empty:
                for i, (_, movie) in enumerate(genre_top.iterrows()):
                    pos_class = "rank-pos rank-pos-top" if i < 3 else "rank-pos"
                    poster = get_poster_html(movie['title'], width=40, border_radius=4)
                    st.markdown(
                        f'<div class="rank-item">'
                        f'<span class="{pos_class}">{str(i+1).zfill(2)}</span>'
                        f'<div class="rank-poster">{poster}</div>'
                        f'<div class="rank-info">'
                        f'<strong>{movie["title"]}</strong><br>'
                        f'<span style="color:#999; font-size:0.85rem;">{movie["avg_rating"]:.1f} '
                        f'· {movie["num_ratings"]} ratings</span>'
                        f'</div></div>',
                        unsafe_allow_html=True,
                    )


# ============================================================
# TAB 4: Análisis de Datos (EDA)
# ============================================================
with tab4:
    st.markdown("### Exploratory Data Analysis")
    st.markdown(
        "Interactive visualizations of the MovieLens dataset to understand patterns in the data."
    )

    # Fila 1: Distribución y Géneros
    eda_col1, eda_col2 = st.columns(2)

    with eda_col1:
        fig_dist = create_rating_distribution(ratings)
        st.plotly_chart(fig_dist, width="stretch")

    with eda_col2:
        fig_genre = create_genre_chart(movies)
        st.plotly_chart(fig_genre, width="stretch")

    # Fila 2: Timeline y Top películas
    eda_col3, eda_col4 = st.columns(2)

    with eda_col3:
        fig_time = create_ratings_over_time(ratings)
        st.plotly_chart(fig_time, width="stretch")

    with eda_col4:
        min_v = st.slider("Minimum ratings:", 10, 200, 50, key="eda_votes")
        fig_top = create_top_movies_chart(movies, ratings, n=15, min_ratings=min_v)
        st.plotly_chart(fig_top, width="stretch")

    # Tabla de stats
    st.markdown("### Dataset Overview")
    col_s1, col_s2, col_s3, col_s4 = st.columns(4)
    col_s1.metric("Movies", f"{summary['total_movies']:,}")
    col_s2.metric("Ratings", f"{summary['total_ratings']:,}")
    col_s3.metric("Users", f"{summary['total_users']:,}")
    col_s4.metric("Avg Rating", summary["avg_rating_global"])


# ============================================================
# TAB 5: Sobre el Proyecto
# ============================================================
with tab5:
    st.markdown("### About This Project")

    col_about1, col_about2 = st.columns([2, 1])

    with col_about1:
        st.markdown("""
        #### Objective
        This project implements a **Movie Recommendation System**
        using Machine Learning techniques. It demonstrates proficiency
        in recommendation algorithms, data processing, and interactive
        application development.

        #### Algorithms

        **Content-Based Filtering**  
        TF-IDF Vectorization → Cosine Similarity → Recommendations  
        Represents movie features as vectors and finds the most similar items.

        **Collaborative Filtering**  
        User-Movie Matrix → SVD Decomposition → User Similarity → Rating Prediction  
        Discovers latent factors to identify users with similar taste.

        **Hybrid Approach**  
        Content Score × 0.4 + Collaborative Score × 0.6 = Final Score  
        Combines both methods with adjustable weights for robust results.
        """)

    with col_about2:
        st.markdown("#### Tech Stack")
        techs = [
            ("Python", "3.10+"),
            ("Scikit-learn", "ML Algorithms"),
            ("Pandas", "Data Processing"),
            ("NumPy", "Numerical Ops"),
            ("Streamlit", "Web Interface"),
            ("Plotly", "Visualizations"),
        ]
        for tech, desc in techs:
            st.markdown(
                f'<div style="padding:0.4rem 0; border-bottom:1px solid #f0f0f0;">'
                f'<strong>{tech}</strong> '
                f'<span style="color:#999; float:right;">{desc}</span></div>',
                unsafe_allow_html=True,
            )

    st.markdown("")
    st.markdown("""
    #### Dataset
    **MovieLens Small** by GroupLens Research  
    ~100,000 ratings · ~600 users · ~9,000 movies · Ratings 0.5–5.0
    """)

    st.markdown(
        '<p class="footer-text">'
        'Developed as part of the academic portfolio — '
        'Tecnicatura en IA & Licenciatura en Informática'
        '</p>',
        unsafe_allow_html=True,
    )
