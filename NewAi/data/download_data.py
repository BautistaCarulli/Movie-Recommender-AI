"""
Script para descargar el dataset MovieLens 100K.
Fuente: https://grouplens.org/datasets/movielens/

Este dataset contiene 100,000 ratings de 943 usuarios sobre 1,682 películas.
"""

import os
import urllib.request
import zipfile
import sys


DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
ZIP_PATH = os.path.join(DATA_DIR, "ml-latest-small.zip")
EXTRACT_DIR = os.path.join(DATA_DIR, "ml-latest-small")


def download_movielens():
    """Descarga y extrae el dataset MovieLens Small."""

    if os.path.exists(EXTRACT_DIR):
        print("✅ El dataset ya existe en:", EXTRACT_DIR)
        return EXTRACT_DIR

    print("📥 Descargando MovieLens Small dataset...")
    print(f"   URL: {DATASET_URL}")

    try:
        urllib.request.urlretrieve(DATASET_URL, ZIP_PATH)
        print("✅ Descarga completada.")
    except Exception as e:
        print(f"❌ Error al descargar: {e}")
        sys.exit(1)

    print("📦 Extrayendo archivos...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
        zip_ref.extractall(DATA_DIR)

    # Limpiar zip
    os.remove(ZIP_PATH)
    print("✅ Dataset listo en:", EXTRACT_DIR)

    return EXTRACT_DIR


if __name__ == "__main__":
    download_movielens()
