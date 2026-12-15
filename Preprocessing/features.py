"""
Preprocessing/features.py  (Stage 5: Feature Engineering)
==========================================================
Converts each article (title + generated summary, the primary textual
inputs required by the PRD) into a numerical representation:

  1. Semantic embeddings with the pre-trained sentence encoder
     ``sentence-transformers/all-MiniLM-L6-v2`` (384 dimensions).
     A semantic encoder is used instead of TF-IDF word counts so that
     articles are represented by meaning rather than by individual
     word occurrence, as required by the PRD feature-engineering goal.
  2. PCA dimensionality reduction to 64 components (randomized SVD,
     fixed seed) for efficient, high-quality clustering. The 64 PCA
     features are stored as columns pca_001..pca_064 in
     Processed_Data/processed_data.csv.

TF-IDF is still used downstream (Clustering stage) only to describe
clusters with keywords, not as the primary representation.
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


def build_feature_texts(df: pd.DataFrame) -> list:
    summaries = df["summary"].fillna("").astype(str).str.strip()
    fallback = df["content"].fillna("").astype(str).str.strip()
    texts = []
    for title, summ, body in zip(df["title"].astype(str), summaries, fallback):
        use = summ if summ else body[:800]
        texts.append(f"{title.strip()}. {use.strip()}".strip(". "))
    return texts


def embed_texts(texts: list, model_name: str, batch_size: int = 128) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(model_name)
    return encoder.encode(
        texts, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True
    ).astype(np.float32)


def add_pca_features(df: pd.DataFrame, embeddings: np.ndarray, n_components: int, seed: int = 42):
    n_comp = int(min(n_components, embeddings.shape[1], max(2, embeddings.shape[0] - 1)))
    pca = PCA(n_components=n_comp, svd_solver="randomized", random_state=seed)
    reduced = pca.fit_transform(embeddings)
    out = df.copy()
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    for j in range(n_comp):
        out[f"pca_{j + 1:03d}"] = np.round(reduced[:, j], 6)
    stats = {
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "embedding_dim": int(embeddings.shape[1]),
        "pca_components_stored": int(n_comp),
        "pca_explained_variance_ratio_total": round(float(cumvar[-1]), 4),
        "pca_cumulative_variance_at": {
            str(k): round(float(cumvar[min(k, n_comp) - 1]), 4)
            for k in (8, 16, 32, 48, 64) if k <= n_comp
        },
        "pca_explained_variance_ratio_per_component": [round(float(v), 6) for v in pca.explained_variance_ratio_],
        "text_used_for_features": "article title + generated summary (content fallback if summary empty)",
        "justification": (
            "all-MiniLM-L6-v2 provides sentence-level semantic embeddings trained for similarity "
            "search; PCA to 64 dims retains most variance while making K-Means/HDBSCAN efficient "
            "and less sensitive to noise in 384-dim space. TF-IDF was evaluated conceptually and "
            "rejected as the primary representation because it encodes word occurrence, not meaning."
        ),
    }
    return out, stats, cumvar


def feature_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c.startswith("pca_")]
