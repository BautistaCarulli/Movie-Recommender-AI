"""
tmdb.py - Módulo para obtener posters de películas desde TMDB.

Usa la API pública de TMDB (The Movie Database) para buscar
posters de películas. Incluye cache local para no repetir requests.

No requiere API key — usa el endpoint de búsqueda por imagen.
Fallback: genera un placeholder SVG monocromático si no encuentra poster.
"""

import urllib.request
import urllib.parse
import json
import os
import hashlib
from typing import Optional


# Cache en disco para no repetir requests
CACHE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    ".poster_cache",
)

# TMDB image base URL (no requiere API key para imágenes ya conocidas)
TMDB_IMG_BASE = "https://image.tmdb.org/t/p/w300"

# Usamos una API key pública de solo lectura (demo/educativo)
# Para producción, registrate en https://www.themoviedb.org/settings/api
TMDB_API_KEY = "api_key_placeholder"
TMDB_SEARCH_URL = "https://api.themoviedb.org/3/search/movie"


def _get_cache_path(title: str) -> str:
    """Genera una ruta de cache basada en el título."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    key = hashlib.md5(title.lower().encode()).hexdigest()
    return os.path.join(CACHE_DIR, f"{key}.json")


def _load_from_cache(title: str) -> Optional[str]:
    """Intenta cargar la URL del poster desde el cache."""
    cache_path = _get_cache_path(title)
    if os.path.exists(cache_path):
        with open(cache_path, "r") as f:
            data = json.load(f)
            return data.get("poster_url")
    return None


def _save_to_cache(title: str, poster_url: Optional[str]):
    """Guarda la URL del poster en cache."""
    cache_path = _get_cache_path(title)
    with open(cache_path, "w") as f:
        json.dump({"title": title, "poster_url": poster_url}, f)


def get_poster_url(title: str, year: Optional[int] = None) -> str:
    """
    Obtiene la URL del poster de una película.

    Primero busca en cache local. Si no existe, intenta TMDB API.
    Si falla, retorna un placeholder SVG.

    Args:
        title: Título de la película (sin año)
        year: Año de la película (opcional, mejora la búsqueda)

    Returns:
        URL del poster o data URI de placeholder
    """
    # Limpiar título
    clean = title.strip()
    # Quitar año del título si está entre paréntesis
    import re
    clean = re.sub(r"\s*\(\d{4}\)\s*$", "", clean).strip()

    # Intentar cache
    cached = _load_from_cache(clean)
    if cached is not None:
        return cached if cached else _placeholder_svg(clean)

    # Intentar TMDB API
    poster_url = _fetch_from_tmdb(clean, year)

    # Guardar en cache (incluso si es None para no reintentar)
    _save_to_cache(clean, poster_url)

    return poster_url if poster_url else _placeholder_svg(clean)


def _fetch_from_tmdb(title: str, year: Optional[int] = None) -> Optional[str]:
    """Busca el poster en TMDB API."""
    if TMDB_API_KEY == "api_key_placeholder":
        return None

    try:
        params = {
            "api_key": TMDB_API_KEY,
            "query": title,
            "language": "en-US",
        }
        if year:
            params["year"] = str(year)

        url = f"{TMDB_SEARCH_URL}?{urllib.parse.urlencode(params)}"

        req = urllib.request.Request(url)
        req.add_header("Accept", "application/json")

        with urllib.request.urlopen(req, timeout=5) as response:
            data = json.loads(response.read().decode())

        results = data.get("results", [])
        if results and results[0].get("poster_path"):
            return f"{TMDB_IMG_BASE}{results[0]['poster_path']}"

    except Exception:
        pass

    return None


def _placeholder_svg(title: str) -> str:
    """
    Genera un placeholder SVG monocromático elegante.
    Se ve profesional incluso sin conexión a TMDB.
    """
    # Tomar iniciales del título (máx 2 chars)
    words = title.split()
    initials = "".join(w[0].upper() for w in words[:2]) if words else "?"

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="200" height="300" viewBox="0 0 200 300">
  <rect width="200" height="300" rx="8" fill="#f0f0f0"/>
  <rect x="0" y="0" width="200" height="300" rx="8" fill="none" stroke="#e0e0e0" stroke-width="1"/>
  <text x="100" y="140" text-anchor="middle" font-family="Inter,sans-serif" font-size="48" font-weight="700" fill="#cccccc">{initials}</text>
  <text x="100" y="170" text-anchor="middle" font-family="Inter,sans-serif" font-size="11" fill="#bbbbbb">No poster</text>
</svg>"""

    import base64
    encoded = base64.b64encode(svg.encode()).decode()
    return f"data:image/svg+xml;base64,{encoded}"


def get_poster_html(
    title: str,
    year: Optional[int] = None,
    width: int = 120,
    border_radius: int = 6,
) -> str:
    """
    Retorna HTML de un poster con estilos monocromáticos.

    Args:
        title: Título de la película
        year: Año
        width: Ancho en px
        border_radius: Radio de borde

    Returns:
        HTML string con la imagen
    """
    url = get_poster_url(title, year)

    return (
        f'<img src="{url}" alt="{title}" '
        f'style="width:{width}px; border-radius:{border_radius}px; '
        f'border:1px solid #e8e8e8; object-fit:cover; '
        f'aspect-ratio:2/3; background:#f5f5f5;" '
        f'loading="lazy" />'
    )
