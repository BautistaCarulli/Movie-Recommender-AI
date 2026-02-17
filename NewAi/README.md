# 🎬 Movie Recommendation System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.0+-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)

**Intelligent Film Recommendation System powered by Machine Learning**

An ML-powered system that recommends movies using three algorithms:
Content-Based Filtering, Collaborative Filtering, and a Hybrid approach.

[Features](#-features) •
[Installation](#-installation) •
[Docker](#-docker) •
[Algorithms](#-algorithms) •
[Project Structure](#-project-structure)

</div>

---

## ✨ Features

- 🔍 **Movie search** with instant results and poster previews
- 🎯 **3 recommendation algorithms** (Content-Based, Collaborative, Hybrid)
- 🖼️ **Movie posters** with TMDB integration and elegant SVG fallbacks
- 📊 **Exploratory Data Analysis** with interactive Plotly charts
- 🏆 **Rankings** by popularity and genre
- 🐳 **Docker ready** — deploy anywhere with one command
- 🎨 **Monochromatic design** — clean black/white/grey aesthetic

## 🚀 Instalación

### Prerrequisitos

- Python 3.10 o superior
- pip (gestor de paquetes)

### Pasos

1. **Clonar el repositorio:**
```bash
git clone https://github.com/tu-usuario/movie-recommender-ai.git
cd movie-recommender-ai
```

2. **Crear entorno virtual (recomendado):**
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

3. **Instalar dependencias:**
```bash
pip install -r requirements.txt
```

4. **Descargar el dataset:**
```bash
python data/download_data.py
```

5. **Ejecutar la aplicación:**
```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

## 🐳 Docker

Run with a single command — no Python setup needed:

```bash
# Build and run
docker-compose up --build

# Or with plain Docker
docker build -t movie-recommender .
docker run -p 8501:8501 movie-recommender
```

Access at `http://localhost:8501`

## 🖼️ Movie Posters (TMDB)

The app displays movie posters using the TMDB API. To enable real posters:

1. Create a free account at [themoviedb.org](https://www.themoviedb.org/)
2. Get an API key from Settings → API
3. Update `TMDB_API_KEY` in `src/tmdb.py`

Without an API key, the app shows clean monochromatic placeholder cards with movie initials — it still looks professional.

## 💡 Uso

### Buscar Películas
Escribe el nombre de una película en la barra de búsqueda y encuentra películas similares basándose en sus características.

### Recomendaciones Personalizadas
Selecciona un usuario del dataset y elige entre tres métodos de recomendación:
- **Content-Based**: Basado en los géneros de las películas que le gustaron
- **Collaborative**: Basado en usuarios con gustos similares
- **Híbrido**: Combinación ponderada de ambos métodos

### Rankings
Explora las películas mejor calificadas por popularidad general o filtradas por género.

### Análisis de Datos
Visualizaciones interactivas que muestran la distribución de ratings, películas por género, actividad temporal y más.

## 🧠 Algoritmos

### 1. Content-Based Filtering
```
Película → TF-IDF Vectorization → Cosine Similarity → Recomendaciones
```
- Transforma los géneros de cada película en vectores TF-IDF
- Calcula la similitud coseno entre vectores
- Recomienda películas con mayor similitud a las preferidas del usuario

### 2. Collaborative Filtering
```
Usuarios × Películas → SVD (Reducción de Dimensionalidad) → Usuarios Similares → Predicción de Ratings
```
- Construye una matriz usuario-película con todos los ratings
- Aplica SVD (Singular Value Decomposition) para encontrar factores latentes
- Encuentra usuarios similares en el espacio reducido
- Predice ratings usando ponderación por similitud

### 3. Hybrid Recommender
```
Content-Based Score × 0.4 + Collaborative Score × 0.6 = Score Híbrido
```
- Normaliza los scores de ambos métodos
- Aplica pesos configurables (por defecto 40% content, 60% collaborative)
- Genera recomendaciones más robustas y diversas

## 📊 Dataset

- **MovieLens Small** por [GroupLens Research](https://grouplens.org/datasets/movielens/)
- ~100,000 ratings
- ~600 usuarios
- ~9,000 películas
- Ratings de 0.5 a 5.0 estrellas

## 📁 Estructura del Proyecto

```
movie-recommender-ai/
│
├── app.py                    # Web application (Streamlit)
├── Dockerfile                # Container configuration
├── docker-compose.yml        # Docker orchestration
├── requirements.txt          # Python dependencies
├── README.md                 # Documentation
├── .gitignore
├── .dockerignore
│
├── .streamlit/
│   └── config.toml           # Streamlit theme (monochrome)
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py        # Data loading & preprocessing
│   ├── recommender.py        # Recommendation engine (3 algorithms)
│   ├── tmdb.py               # Movie poster integration
│   └── utils.py              # Charts & helper functions
│
├── data/
│   ├── download_data.py      # Auto dataset download
│   └── ml-latest-small/      # Dataset (auto-downloaded)
│
├── notebooks/
└── assets/
```

## 🛠️ Tecnologías

| Tecnología | Versión | Uso |
|---|---|---|
| **Python** | 3.10+ | Lenguaje principal |
| **Scikit-learn** | 1.3+ | Algoritmos de ML (TF-IDF, SVD, Cosine Similarity) |
| **Pandas** | 2.0+ | Manipulación y análisis de datos |
| **NumPy** | 1.24+ | Operaciones numéricas |
| **Streamlit** | 1.28+ | Framework para la interfaz web |
| **Plotly** | 5.18+ | Interactive visualizations |
| **Docker** | — | Containerization & deploy |

## 🚀 Deploy to Streamlit Cloud

1. Push your code to a GitHub repository
2. Go to [share.streamlit.io](https://share.streamlit.io/)
3. Connect your repo and select `app.py`
4. Deploy — your app gets a public URL!

## 📈 Possible Improvements

- [ ] User login system for personalized ratings
- [ ] Matrix Factorization with ALS
- [ ] Neural Collaborative Filtering (deep learning)
- [ ] Full TMDB poster integration
- [ ] Unit tests with pytest
- [ ] Deploy to Streamlit Cloud / Railway

## 📄 Licencia

Este proyecto es de uso educativo y forma parte del portfolio académico.

Dataset: [MovieLens](https://grouplens.org/datasets/movielens/) - Se usa bajo los términos de GroupLens.

---

<div align="center">

Desarrollado con ❤️ como proyecto de portfolio

**Tecnicatura en Inteligencia Artificial & Licenciatura en Informática**

</div>
