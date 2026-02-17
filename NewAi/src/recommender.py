"""
recommender.py - Motor de Recomendación de Películas.

Implementa tres algoritmos de recomendación:
1. Content-Based Filtering (basado en géneros y características)
2. Collaborative Filtering (basado en similitud entre usuarios)
3. Híbrido (combinación de ambos)

Técnicas utilizadas:
- TF-IDF Vectorization para features de texto
- Cosine Similarity para medir similitud
- KNN para encontrar vecinos más cercanos
- SVD (Singular Value Decomposition) para reducción de dimensionalidad
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import TruncatedSVD
from typing import List, Tuple, Optional


class ContentBasedRecommender:
    """
    Recomendador basado en contenido.

    Utiliza TF-IDF sobre los géneros y títulos de las películas
    para encontrar películas similares a las que le gustaron al usuario.
    """

    def __init__(self, movies: pd.DataFrame):
        self.movies = movies.copy()
        self.tfidf_matrix = None
        self.tfidf_vectorizer = None
        self._build_model()

    def _build_model(self):
        """Construye la matriz TF-IDF a partir de los géneros."""
        # Crear feature combinando géneros
        self.movies["features"] = self.movies["genres"].apply(
            lambda x: x.replace("|", " ") if x != "(no genres listed)" else ""
        )

        # Vectorizar con TF-IDF
        self.tfidf_vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=5000
        )
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(
            self.movies["features"]
        )

    def get_similar_movies(
        self, movie_id: int, n: int = 10
    ) -> pd.DataFrame:
        """
        Encuentra películas similares a una película dada.

        Args:
            movie_id: ID de la película de referencia
            n: Número de recomendaciones a retornar

        Returns:
            DataFrame con películas similares y su score de similitud
        """
        # Obtener índice de la película
        idx = self.movies[self.movies["movieId"] == movie_id].index
        if len(idx) == 0:
            return pd.DataFrame()
        idx = idx[0]

        # Calcular similitud coseno
        sim_scores = cosine_similarity(
            self.tfidf_matrix[idx:idx+1],
            self.tfidf_matrix
        ).flatten()

        # Obtener top N (excluyendo la misma película)
        similar_indices = sim_scores.argsort()[::-1][1:n+1]

        results = self.movies.iloc[similar_indices][
            ["movieId", "title", "genres", "year"]
        ].copy()
        results["similarity_score"] = sim_scores[similar_indices].round(4)

        return results.reset_index(drop=True)

    def recommend_for_user(
        self,
        user_ratings: pd.DataFrame,
        movies_df: pd.DataFrame,
        n: int = 10,
    ) -> pd.DataFrame:
        """
        Recomienda películas basándose en las películas que le gustaron al usuario.

        Args:
            user_ratings: DataFrame con ratings del usuario (movieId, rating)
            movies_df: DataFrame completo de películas con stats
            n: Número de recomendaciones

        Returns:
            DataFrame con recomendaciones
        """
        # Películas que le gustaron al usuario (rating >= 4)
        liked = user_ratings[user_ratings["rating"] >= 4.0]
        if liked.empty:
            liked = user_ratings.nlargest(3, "rating")

        # Encontrar películas similares a las que le gustaron
        all_similar = []
        for _, row in liked.iterrows():
            similar = self.get_similar_movies(row["movieId"], n=20)
            if not similar.empty:
                similar["base_rating"] = row["rating"]
                all_similar.append(similar)

        if not all_similar:
            return pd.DataFrame()

        recommendations = pd.concat(all_similar, ignore_index=True)

        # Excluir películas ya vistas
        watched_ids = set(user_ratings["movieId"].values)
        recommendations = recommendations[
            ~recommendations["movieId"].isin(watched_ids)
        ]

        # Ponderar por score de similitud y rating del usuario
        recommendations["weighted_score"] = (
            recommendations["similarity_score"] * recommendations["base_rating"]
        )

        # Agrupar por película y promediar scores
        recommendations = (
            recommendations.groupby(["movieId", "title", "genres", "year"])
            .agg(
                avg_similarity=("similarity_score", "mean"),
                weighted_score=("weighted_score", "mean"),
                times_recommended=("similarity_score", "count"),
            )
            .reset_index()
        )

        # Ordenar y retornar top N
        recommendations = recommendations.sort_values(
            "weighted_score", ascending=False
        ).head(n)

        return recommendations.reset_index(drop=True)


class CollaborativeRecommender:
    """
    Recomendador basado en filtrado colaborativo.

    Utiliza la similitud entre usuarios (User-Based Collaborative Filtering)
    para encontrar usuarios similares y recomendar películas
    que a esos usuarios les gustaron.

    También implementa Item-Based Collaborative Filtering
    usando la similitud entre ítems.
    """

    def __init__(self, ratings: pd.DataFrame, n_components: int = 50):
        self.ratings = ratings
        self.n_components = n_components
        self.user_movie_matrix = None
        self.user_movie_matrix_filled = None
        self.svd_model = None
        self.user_factors = None
        self.item_similarity = None
        self._build_model()

    def _build_model(self):
        """Construye la matriz usuario-película y aplica SVD."""
        # Crear matriz pivote
        self.user_movie_matrix = self.ratings.pivot_table(
            index="userId",
            columns="movieId",
            values="rating"
        )

        # Rellenar NaN con 0 para SVD
        self.user_movie_matrix_filled = self.user_movie_matrix.fillna(0)

        # Aplicar SVD para reducir dimensionalidad
        n_comp = min(self.n_components, min(self.user_movie_matrix_filled.shape) - 1)
        self.svd_model = TruncatedSVD(n_components=n_comp, random_state=42)
        self.user_factors = self.svd_model.fit_transform(
            self.user_movie_matrix_filled
        )

    def find_similar_users(
        self, user_id: int, n: int = 5
    ) -> List[Tuple[int, float]]:
        """
        Encuentra usuarios similares a un usuario dado.

        Args:
            user_id: ID del usuario
            n: Número de usuarios similares a retornar

        Returns:
            Lista de tuplas (userId, similarity_score)
        """
        if user_id not in self.user_movie_matrix.index:
            return []

        user_idx = list(self.user_movie_matrix.index).index(user_id)
        user_vector = self.user_factors[user_idx:user_idx+1]

        # Calcular similitud coseno en el espacio reducido
        similarities = cosine_similarity(user_vector, self.user_factors).flatten()

        # Obtener top N (excluyendo al mismo usuario)
        similar_indices = similarities.argsort()[::-1][1:n+1]
        similar_users = [
            (self.user_movie_matrix.index[i], round(similarities[i], 4))
            for i in similar_indices
        ]

        return similar_users

    def recommend_for_user(
        self,
        user_id: int,
        movies: pd.DataFrame,
        n: int = 10,
    ) -> pd.DataFrame:
        """
        Recomienda películas usando filtrado colaborativo.

        Args:
            user_id: ID del usuario
            movies: DataFrame de películas
            n: Número de recomendaciones

        Returns:
            DataFrame con recomendaciones
        """
        if user_id not in self.user_movie_matrix.index:
            return pd.DataFrame()

        # Encontrar usuarios similares
        similar_users = self.find_similar_users(user_id, n=10)
        if not similar_users:
            return pd.DataFrame()

        # Películas ya vistas por el usuario
        user_ratings = self.user_movie_matrix.loc[user_id]
        watched_movies = set(user_ratings.dropna().index)

        # Calcular predicción ponderada
        predictions = {}
        for sim_user_id, sim_score in similar_users:
            sim_user_ratings = self.user_movie_matrix.loc[sim_user_id]
            for movie_id, rating in sim_user_ratings.dropna().items():
                if movie_id not in watched_movies:
                    if movie_id not in predictions:
                        predictions[movie_id] = {"weighted_sum": 0, "sim_sum": 0}
                    predictions[movie_id]["weighted_sum"] += sim_score * rating
                    predictions[movie_id]["sim_sum"] += abs(sim_score)

        # Calcular predicción final
        pred_list = []
        for movie_id, vals in predictions.items():
            if vals["sim_sum"] > 0:
                predicted_rating = vals["weighted_sum"] / vals["sim_sum"]
                pred_list.append({
                    "movieId": movie_id,
                    "predicted_rating": round(predicted_rating, 2)
                })

        if not pred_list:
            return pd.DataFrame()

        pred_df = pd.DataFrame(pred_list)
        pred_df = pred_df.sort_values("predicted_rating", ascending=False).head(n)

        # Agregar info de películas
        result = pred_df.merge(
            movies[["movieId", "title", "genres", "year"]],
            on="movieId",
            how="left"
        )

        return result.reset_index(drop=True)


class HybridRecommender:
    """
    Recomendador Híbrido.

    Combina Content-Based y Collaborative Filtering para
    generar recomendaciones más robustas y precisas.

    El peso de cada método se puede ajustar dinámicamente.
    """

    def __init__(
        self,
        content_recommender: ContentBasedRecommender,
        collaborative_recommender: CollaborativeRecommender,
        content_weight: float = 0.4,
        collaborative_weight: float = 0.6,
    ):
        self.content_rec = content_recommender
        self.collab_rec = collaborative_recommender
        self.content_weight = content_weight
        self.collaborative_weight = collaborative_weight

    def recommend(
        self,
        user_id: int,
        movies: pd.DataFrame,
        ratings: pd.DataFrame,
        n: int = 10,
    ) -> pd.DataFrame:
        """
        Genera recomendaciones híbridas combinando ambos métodos.

        Args:
            user_id: ID del usuario
            movies: DataFrame de películas
            ratings: DataFrame de ratings
            n: Número de recomendaciones

        Returns:
            DataFrame con recomendaciones híbridas
        """
        # Obtener ratings del usuario
        user_ratings = ratings[ratings["userId"] == user_id]
        if user_ratings.empty:
            return pd.DataFrame()

        # Recomendaciones Content-Based
        content_recs = self.content_rec.recommend_for_user(
            user_ratings, movies, n=n*2
        )

        # Recomendaciones Collaborative
        collab_recs = self.collab_rec.recommend_for_user(
            user_id, movies, n=n*2
        )

        # Combinar resultados
        if content_recs.empty and collab_recs.empty:
            return pd.DataFrame()

        if content_recs.empty:
            return collab_recs.head(n)

        if collab_recs.empty:
            return content_recs.head(n)

        # Normalizar scores
        if "weighted_score" in content_recs.columns:
            max_score = content_recs["weighted_score"].max()
            if max_score > 0:
                content_recs["normalized_score"] = (
                    content_recs["weighted_score"] / max_score
                )
            else:
                content_recs["normalized_score"] = 0
        else:
            content_recs["normalized_score"] = 0

        if "predicted_rating" in collab_recs.columns:
            max_rating = collab_recs["predicted_rating"].max()
            if max_rating > 0:
                collab_recs["normalized_score"] = (
                    collab_recs["predicted_rating"] / max_rating
                )
            else:
                collab_recs["normalized_score"] = 0
        else:
            collab_recs["normalized_score"] = 0

        # Merge ambos resultados
        content_scores = content_recs[["movieId", "normalized_score"]].rename(
            columns={"normalized_score": "content_score"}
        )
        collab_scores = collab_recs[["movieId", "normalized_score"]].rename(
            columns={"normalized_score": "collab_score"}
        )

        combined = content_scores.merge(collab_scores, on="movieId", how="outer")
        combined["content_score"] = combined["content_score"].fillna(0)
        combined["collab_score"] = combined["collab_score"].fillna(0)

        # Score final ponderado
        combined["hybrid_score"] = (
            self.content_weight * combined["content_score"]
            + self.collaborative_weight * combined["collab_score"]
        ).round(4)

        # Ordenar y agregar info
        combined = combined.sort_values("hybrid_score", ascending=False).head(n)
        result = combined.merge(
            movies[["movieId", "title", "genres", "year"]],
            on="movieId",
            how="left"
        )

        return result.reset_index(drop=True)


# --- Funciones de utilidad para búsqueda ---

def search_movies(
    movies: pd.DataFrame, query: str, n: int = 10
) -> pd.DataFrame:
    """
    Busca películas por título.

    Args:
        movies: DataFrame de películas
        query: Texto a buscar en el título
        n: Máximo de resultados

    Returns:
        DataFrame con películas que coinciden
    """
    query_lower = query.lower()
    mask = movies["title"].str.lower().str.contains(query_lower, na=False)
    results = movies[mask].head(n)
    return results[["movieId", "title", "genres", "year"]].reset_index(drop=True)


def get_popular_movies(
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
    n: int = 10,
    min_ratings: int = 50,
) -> pd.DataFrame:
    """
    Retorna las películas más populares (mayor promedio con mínimo de votos).

    Args:
        movies: DataFrame de películas
        ratings: DataFrame de ratings
        n: Número de películas a retornar
        min_ratings: Mínimo de ratings para ser considerada

    Returns:
        DataFrame con películas populares
    """
    stats = ratings.groupby("movieId").agg(
        avg_rating=("rating", "mean"),
        num_ratings=("rating", "count"),
    ).reset_index()

    # Filtrar por mínimo de ratings
    popular = stats[stats["num_ratings"] >= min_ratings]
    popular = popular.sort_values("avg_rating", ascending=False).head(n)

    result = popular.merge(
        movies[["movieId", "title", "genres", "year"]],
        on="movieId",
        how="left"
    )
    result["avg_rating"] = result["avg_rating"].round(2)

    return result.reset_index(drop=True)


def get_genre_recommendations(
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
    genre: str,
    n: int = 10,
    min_ratings: int = 10,
) -> pd.DataFrame:
    """
    Recomienda las mejores películas de un género específico.

    Args:
        movies: DataFrame de películas
        ratings: DataFrame de ratings
        genre: Género a filtrar
        n: Número de resultados
        min_ratings: Mínimo de ratings

    Returns:
        DataFrame con mejores películas del género
    """
    genre_movies = movies[
        movies["genres"].str.contains(genre, case=False, na=False)
    ]

    stats = ratings[ratings["movieId"].isin(genre_movies["movieId"])].groupby(
        "movieId"
    ).agg(
        avg_rating=("rating", "mean"),
        num_ratings=("rating", "count"),
    ).reset_index()

    filtered = stats[stats["num_ratings"] >= min_ratings]
    filtered = filtered.sort_values("avg_rating", ascending=False).head(n)

    result = filtered.merge(
        movies[["movieId", "title", "genres", "year"]],
        on="movieId",
        how="left"
    )
    result["avg_rating"] = result["avg_rating"].round(2)

    return result.reset_index(drop=True)
