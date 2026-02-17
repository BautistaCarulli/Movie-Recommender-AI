"""
utils.py - Funciones auxiliares y de visualización.

Contiene funciones para crear gráficos, formatear datos
y otras utilidades usadas en la aplicación.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import List


# Paleta monocromática profesional
MONO_PALETTE = [
    "#1a1a1a", "#333333", "#4d4d4d", "#666666",
    "#808080", "#999999", "#b3b3b3", "#cccccc",
]
MONO_SCALE = [[0, "#cccccc"], [0.5, "#666666"], [1, "#1a1a1a"]]

PLOTLY_LAYOUT = dict(
    template="plotly_white",
    font=dict(family="Inter, sans-serif", size=12, color="#333333"),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    title_font=dict(size=14, color="#111111", family="Inter, sans-serif"),
    margin=dict(t=50, b=30, l=20, r=20),
)


def create_rating_distribution(ratings: pd.DataFrame) -> go.Figure:
    """
    Crea un histograma de la distribución de ratings.

    Args:
        ratings: DataFrame de ratings

    Returns:
        Figura de Plotly
    """
    fig = px.histogram(
        ratings,
        x="rating",
        nbins=10,
        title="Rating Distribution",
        labels={"rating": "Rating", "count": "Count"},
        color_discrete_sequence=["#333333"],
    )
    fig.update_layout(
        **PLOTLY_LAYOUT,
        bargap=0.1,
        xaxis=dict(gridcolor="#f0f0f0"),
        yaxis=dict(gridcolor="#f0f0f0"),
    )
    return fig


def create_genre_chart(movies: pd.DataFrame) -> go.Figure:
    """
    Crea un gráfico de barras con la cantidad de películas por género.

    Args:
        movies: DataFrame de películas

    Returns:
        Figura de Plotly
    """
    # Contar películas por género
    genre_counts = {}
    for genres in movies["genre_list"]:
        for genre in genres:
            genre_counts[genre] = genre_counts.get(genre, 0) + 1

    genre_df = pd.DataFrame(
        list(genre_counts.items()),
        columns=["Genre", "Count"]
    ).sort_values("Count", ascending=True)

    fig = px.bar(
        genre_df,
        x="Count",
        y="Genre",
        orientation="h",
        title="Movies by Genre",
        color="Count",
        color_continuous_scale=MONO_SCALE,
    )
    fig.update_layout(
        **PLOTLY_LAYOUT,
        height=500,
        coloraxis_showscale=False,
        xaxis=dict(gridcolor="#f0f0f0"),
        yaxis=dict(gridcolor="#f0f0f0"),
    )
    return fig


def create_ratings_over_time(ratings: pd.DataFrame) -> go.Figure:
    """
    Crea un gráfico de línea mostrando ratings a lo largo del tiempo.

    Args:
        ratings: DataFrame de ratings

    Returns:
        Figura de Plotly
    """
    ratings_by_month = (
        ratings.set_index("datetime")
        .resample("M")["rating"]
        .count()
        .reset_index()
    )
    ratings_by_month.columns = ["Date", "Count"]

    fig = px.line(
        ratings_by_month,
        x="Date",
        y="Count",
        title="Rating Activity Over Time",
        labels={"Count": "Number of Ratings"},
    )
    fig.update_traces(line=dict(color="#333333", width=2))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        xaxis=dict(gridcolor="#f0f0f0"),
        yaxis=dict(gridcolor="#f0f0f0"),
    )
    return fig


def create_top_movies_chart(
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
    n: int = 15,
    min_ratings: int = 50,
) -> go.Figure:
    """
    Crea un gráfico de barras con las películas mejor calificadas.

    Args:
        movies: DataFrame de películas
        ratings: DataFrame de ratings
        n: Top N películas
        min_ratings: Mínimo de ratings

    Returns:
        Figura de Plotly
    """
    stats = ratings.groupby("movieId").agg(
        avg_rating=("rating", "mean"),
        num_ratings=("rating", "count"),
    ).reset_index()

    top = stats[stats["num_ratings"] >= min_ratings].nlargest(n, "avg_rating")
    top = top.merge(movies[["movieId", "title"]], on="movieId")
    top["avg_rating"] = top["avg_rating"].round(2)

    # Acortar títulos largos
    top["short_title"] = top["title"].apply(
        lambda x: x[:35] + "..." if len(x) > 35 else x
    )

    fig = px.bar(
        top.sort_values("avg_rating"),
        x="avg_rating",
        y="short_title",
        orientation="h",
        title=f"Top {n} Highest Rated (min. {min_ratings} votes)",
        labels={"avg_rating": "Avg Rating", "short_title": ""},
        color="avg_rating",
        color_continuous_scale=MONO_SCALE,
        text="avg_rating",
    )
    fig.update_traces(textposition="outside", textfont=dict(size=10, color="#555"))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        height=500,
        coloraxis_showscale=False,
        xaxis=dict(gridcolor="#f0f0f0"),
        yaxis=dict(gridcolor="#f0f0f0"),
    )
    return fig


def format_movie_card(movie: pd.Series) -> str:
    """
    Formatea la información de una película como texto Markdown.

    Args:
        movie: Serie de Pandas con datos de la película

    Returns:
        String formateado en Markdown
    """
    genres = movie.get("genres", "N/A")
    if genres and genres != "(no genres listed)":
        genre_badges = " | ".join(genres.split("|"))
    else:
        genre_badges = "Sin género"

    year = movie.get("year", "")
    year_str = f" ({int(year)})" if pd.notna(year) else ""

    card = f"**{movie['title']}**{year_str}\n"
    card += f"🎭 {genre_badges}\n"

    if "avg_rating" in movie.index and pd.notna(movie.get("avg_rating")):
        card += f"⭐ {movie['avg_rating']:.1f}/5.0"
        if "num_ratings" in movie.index:
            card += f" ({int(movie['num_ratings'])} votos)"
    elif "predicted_rating" in movie.index:
        card += f"🔮 Rating predicho: {movie['predicted_rating']:.1f}/5.0"
    elif "similarity_score" in movie.index:
        card += f"📐 Similitud: {movie['similarity_score']:.2%}"
    elif "hybrid_score" in movie.index:
        card += f"🎯 Score híbrido: {movie['hybrid_score']:.4f}"

    return card


def get_all_genres(movies: pd.DataFrame) -> List[str]:
    """
    Extrae todos los géneros únicos del dataset.

    Args:
        movies: DataFrame de películas

    Returns:
        Lista ordenada de géneros
    """
    genres = set()
    for genre_list in movies["genre_list"]:
        genres.update(genre_list)
    return sorted(genres)
