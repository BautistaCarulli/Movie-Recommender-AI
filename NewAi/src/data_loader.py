"""
data_loader.py - Módulo de carga y preprocesamiento de datos.

Carga el dataset MovieLens Small y prepara los DataFrames
necesarios para el sistema de recomendación.
"""

import os
import pandas as pd
from data.download_data import download_movielens


# Ruta base del proyecto
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "ml-latest-small")


def ensure_data_exists():
    """Verifica que el dataset exista, si no lo descarga."""
    if not os.path.exists(DATA_DIR):
        print("⚠️  Dataset no encontrado. Descargando...")
        download_movielens()


def load_movies() -> pd.DataFrame:
    """
    Carga el dataset de películas.

    Returns:
        DataFrame con columnas: movieId, title, genres
    """
    ensure_data_exists()
    movies_path = os.path.join(DATA_DIR, "movies.csv")
    movies = pd.read_csv(movies_path)

    # Extraer año del título
    movies["year"] = movies["title"].str.extract(r"\((\d{4})\)")
    movies["year"] = pd.to_numeric(movies["year"], errors="coerce")

    # Limpiar título (quitar año)
    movies["clean_title"] = movies["title"].str.replace(r"\s*\(\d{4}\)\s*$", "", regex=True).str.strip()

    # Separar géneros en lista
    movies["genre_list"] = movies["genres"].apply(
        lambda x: x.split("|") if x != "(no genres listed)" else []
    )

    return movies


def load_ratings() -> pd.DataFrame:
    """
    Carga el dataset de ratings.

    Returns:
        DataFrame con columnas: userId, movieId, rating, timestamp
    """
    ensure_data_exists()
    ratings_path = os.path.join(DATA_DIR, "ratings.csv")
    ratings = pd.read_csv(ratings_path)

    # Convertir timestamp a datetime
    ratings["datetime"] = pd.to_datetime(ratings["timestamp"], unit="s")

    return ratings


def load_tags() -> pd.DataFrame:
    """
    Carga los tags asignados por los usuarios.

    Returns:
        DataFrame con columnas: userId, movieId, tag, timestamp
    """
    ensure_data_exists()
    tags_path = os.path.join(DATA_DIR, "tags.csv")
    tags = pd.read_csv(tags_path)
    tags["tag"] = tags["tag"].str.lower().str.strip()
    return tags


def get_movie_stats(movies: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula estadísticas por película: promedio de rating,
    número de ratings, etc.

    Args:
        movies: DataFrame de películas
        ratings: DataFrame de ratings

    Returns:
        DataFrame de películas con estadísticas agregadas
    """
    stats = ratings.groupby("movieId").agg(
        avg_rating=("rating", "mean"),
        num_ratings=("rating", "count"),
        min_rating=("rating", "min"),
        max_rating=("rating", "max"),
    ).reset_index()

    movie_stats = movies.merge(stats, on="movieId", how="left")
    movie_stats["avg_rating"] = movie_stats["avg_rating"].round(2)
    movie_stats["num_ratings"] = movie_stats["num_ratings"].fillna(0).astype(int)

    return movie_stats


def get_user_movie_matrix(ratings: pd.DataFrame) -> pd.DataFrame:
    """
    Crea la matriz usuario-película (pivot table).

    Args:
        ratings: DataFrame de ratings

    Returns:
        DataFrame pivoteado (usuarios x películas)
    """
    matrix = ratings.pivot_table(
        index="userId",
        columns="movieId",
        values="rating"
    )
    return matrix


def get_dataset_summary(movies: pd.DataFrame, ratings: pd.DataFrame) -> dict:
    """
    Retorna un resumen del dataset.

    Returns:
        Diccionario con métricas del dataset
    """
    return {
        "total_movies": len(movies),
        "total_ratings": len(ratings),
        "total_users": ratings["userId"].nunique(),
        "avg_rating_global": round(ratings["rating"].mean(), 2),
        "rating_range": f"{ratings['rating'].min()} - {ratings['rating'].max()}",
        "genres": sorted(
            set(g for genres in movies["genre_list"] for g in genres if g)
        ),
    }
