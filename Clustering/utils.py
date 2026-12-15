"""
Clustering/utils.py
===================
Shared helpers for Stages 6-7 (Clustering + Cluster Labeling):
loading PCA features, TF-IDF keyword extraction, representative-article
selection, LLM label generation with a deterministic keyword fallback,
and base64 chart helpers (visuals embedded in Cluster_Data/summary.json,
so no extra visual files are created).
"""

import base64
import io
import json
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parent.parent


def load_config() -> dict:
    with open(Path(__file__).resolve().parent / "config.json", encoding="utf-8") as f:
        return json.load(f)


def resolve(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else ROOT_DIR / p


def load_features(processed_csv: Path):
    """Return (df_without_pca_cols, X_pca_matrix, pca_column_names)."""
    df = pd.read_csv(processed_csv, low_memory=False)
    pca_cols = sorted([c for c in df.columns if c.startswith("pca_")])
    if not pca_cols:
        raise ValueError(f"No pca_* feature columns found in {processed_csv}; run Preprocessing first.")
    X = df[pca_cols].to_numpy(dtype=np.float64)
    X = np.nan_to_num(X)
    return df, X, pca_cols


def build_tfidf(texts, max_features: int = 4000):
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(max_features=max_features, stop_words="english",
                          ngram_range=(1, 2), min_df=3, sublinear_tf=True)
    matrix = vec.fit_transform(texts)
    return vec, matrix


def top_terms_per_cluster(tfidf_matrix, feature_names, cluster_ids, top_n: int = 10) -> dict:
    """Mean TF-IDF per cluster -> highest-weight terms (cluster descriptors)."""
    out = {}
    for cid in sorted(set(int(c) for c in cluster_ids)):
        mask = np.array([int(c) == cid for c in cluster_ids])
        if mask.sum() == 0:
            continue
        mean_vec = np.asarray(tfidf_matrix[mask].mean(axis=0)).ravel()
        idx = np.argsort(mean_vec)[::-1][:top_n]
        out[cid] = [{"term": feature_names[i], "weight": round(float(mean_vec[i]), 4)} for i in idx]
    return out


def representative_indices(X, cluster_ids, n_per_cluster: int = 5) -> dict:
    """Articles nearest to each cluster centroid (most prototypical members)."""
    out = {}
    X = np.asarray(X)
    for cid in sorted(set(int(c) for c in cluster_ids)):
        idx = np.where(np.array(cluster_ids) == cid)[0]
        if len(idx) == 0:
            continue
        centroid = X[idx].mean(axis=0)
        dists = np.linalg.norm(X[idx] - centroid, axis=1)
        nearest = idx[np.argsort(dists)[:n_per_cluster]]
        out[cid] = [int(i) for i in nearest]
    return out


def _read_env_value(key: str) -> str:
    env_path = ROOT_DIR / ".env"
    if key in os.environ:
        return os.environ[key].strip()
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if line.startswith(f"{key}="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def llm_cluster_label(titles_summaries: list, top_terms: list, cfg: dict):
    """Ask the configured local LLM gateway for a short cluster label.

    Returns (label_or_None, provider_description). API keys are read from
    the environment/.env at runtime and are never written to any output.
    """
    import urllib.request

    base_url = _read_env_value("CUSTOM_LLM_BASE_URL")
    model = _read_env_value("CUSTOM_LLM_MODEL")
    api_key = _read_env_value("CUSTOM_LLM_API_KEY")
    if not base_url or not model:
        return None, "LLM gateway not configured (CUSTOM_LLM_BASE_URL/MODEL missing)"
    samples = "\n".join(f"- {t} | {s}" for t, s in titles_summaries[:8])
    prompt = (
        "The following are representative news articles (title | summary) from one topic cluster. "
        "Top keywords: " + ", ".join(top_terms[:8]) + "\n\n" + samples + "\n\n"
        "Reply with ONLY a short human-readable category label (2-5 words, Title Case) "
        "naming the common topic of this cluster. No punctuation, no explanation."
    )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": 30,
    }
    timeout = int(cfg.get("timeout_seconds", 30))
    last_err = None
    for _attempt in range(int(cfg.get("retries", 2)) + 1):
        try:
            req = urllib.request.Request(
                base_url, data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json",
                         "Authorization": f"Bearer {api_key}"} if api_key else {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["choices"][0]["message"]["content"].strip()
            text = re.sub(r"\s+", " ", text).strip(' \n\r\t."\'')
            if 2 <= len(text) <= 60 and "\n" not in text:
                return text, f"LLM gateway model={model} via CUSTOM_LLM_BASE_URL"
        except Exception as exc:
            last_err = exc
    return None, f"LLM gateway unavailable ({last_err})"


def keyword_fallback_label(top_terms: list) -> str:
    terms = [t["term"] if isinstance(t, dict) else str(t) for t in top_terms[:3]]
    label = " ".join(w.capitalize() for term in terms for w in term.split()[:2])[:60].strip()
    return label or "General News"


def fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def visual_cluster_sizes(sizes: dict, labels: dict):
    ordered = sorted(sizes.items(), key=lambda kv: -kv[1])
    names = [f"{cid}: {labels.get(cid, '')}"[:42] for cid, _ in ordered]
    vals = [v for _, v in ordered]
    fig, ax = plt.subplots(figsize=(10, max(4.0, len(vals) * 0.42)))
    bars = ax.barh(names[::-1], vals[::-1], color="#4C72B0")
    ax.set_xlabel("Articles")
    ax.set_title("Cluster sizes (articles per cluster)")
    for bar, v in zip(bars, vals[::-1]):
        ax.text(v + max(vals) * 0.01, bar.get_y() + bar.get_height() / 2, f"{v:,}", va="center")
    ax.set_xlim(0, max(vals) * 1.22 if vals else 1)
    ax.grid(axis="x", alpha=0.3)
    return {
        "title": "Cluster sizes",
        "description": "Number of articles assigned to each cluster, ordered by size. Severe imbalance would make downstream supervised training unreliable.",
        "format": "png;base64",
        "image_png_base64": fig_to_base64(fig),
        "data": {str(k): int(v) for k, v in sizes.items()},
    }


def visual_silhouette_curve(experiments: list):
    ks = [e["k"] for e in experiments if e.get("algorithm") == "kmeans"]
    sils = [e["silhouette_sample"] for e in experiments if e.get("algorithm") == "kmeans"]
    if not ks:
        return None
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.plot(ks, sils, marker="o", color="#4C72B0", linewidth=2)
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Silhouette score (sample)")
    ax.set_title("K-Means experiment: silhouette score vs k")
    ax.grid(alpha=0.3)
    for k, s in zip(ks, sils):
        ax.annotate(f"{s:.3f}", (k, s), textcoords="offset points", xytext=(0, 8), ha="center")
    return {
        "title": "Silhouette score vs number of clusters (K-Means sweep)",
        "description": "Internal clustering-quality metric across the K-Means k sweep. The final k also had to satisfy minimum/maximum cluster-size constraints.",
        "format": "png;base64",
        "image_png_base64": fig_to_base64(fig),
        "data": {"k": ks, "silhouette": sils},
    }


def visual_pca_scatter(X, cluster_ids, labels: dict, sample: int = 8000, seed: int = 42):
    """PC1 vs PC2 scatter colored by cluster (stored features are already PCA components)."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(X)) if len(X) <= sample else rng.choice(len(X), size=sample, replace=False)
    idx = np.sort(idx)
    fig, ax = plt.subplots(figsize=(10, 6))
    unique = sorted(set(int(c) for c in np.asarray(cluster_ids)[idx]))
    cmap = plt.get_cmap("tab20")
    for j, cid in enumerate(unique):
        m = np.asarray(cluster_ids)[idx] == cid
        ax.scatter(X[idx][m, 0], X[idx][m, 1], s=4, alpha=0.55,
                   color=cmap(j % 20), label=f"{cid}: {labels.get(cid, '')}"[:38])
    ax.set_xlabel("PCA component 1")
    ax.set_ylabel("PCA component 2")
    ax.set_title("Articles in PCA space, colored by cluster (sample)")
    ax.legend(loc="upper right", fontsize=7, markerscale=3, framealpha=0.9)
    ax.grid(alpha=0.25)
    return {
        "title": "Cluster visualization in PCA space (PC1 vs PC2)",
        "description": f"Sample of {len(idx):,} articles plotted by their first two stored PCA features and colored by final cluster. Separation/blobs indicate semantic grouping quality.",
        "format": "png;base64",
        "image_png_base64": fig_to_base64(fig),
        "data": {"sample_size": int(len(idx)), "clusters_shown": [int(c) for c in unique]},
    }


# ---------------------------------------------------------------------------
# Direct category assignment (sentence-transformers, cosine similarity)
# ---------------------------------------------------------------------------

def first_sentences(text: str, n: int = 3) -> str:
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", str(text or "")) if p.strip()]
    return " ".join(parts[:int(n)]).strip()


def embed_texts(texts: list, model_name: str, batch_size: int = 128):
    """Embed texts with a small sentence-transformers model (normalized vectors)."""
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(model_name)
    return encoder.encode(
        texts, batch_size=int(batch_size), show_progress_bar=True, normalize_embeddings=True
    ).astype(np.float32)


def cosine_assign(article_emb, category_emb):
    """Return (best_idx, best_score, second_idx, second_score) per article."""
    sims = np.asarray(article_emb) @ np.asarray(category_emb).T  # (n, n_categories)
    best_idx = sims.argmax(axis=1)
    best_score = sims[np.arange(len(sims)), best_idx]
    masked = sims.copy()
    masked[np.arange(len(sims)), best_idx] = -np.inf
    second_idx = masked.argmax(axis=1)
    second_score = masked[np.arange(len(sims)), second_idx]
    return best_idx, best_score, second_idx, second_score


def visual_other_share(sweep: list):
    thresholds = [r["threshold"] for r in sweep]
    shares = [r["other_share_pct"] for r in sweep]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.plot(thresholds, shares, marker="o", color="#C44E52", linewidth=2)
    ax.set_xlabel("Cosine similarity threshold")
    ax.set_ylabel("Share labeled Other (%)")
    ax.set_title("Direct category assignment: Other share vs threshold")
    ax.grid(alpha=0.3)
    for t, s in zip(thresholds, shares):
        ax.annotate(f"{s:.1f}%", (t, s), textcoords="offset points", xytext=(0, 8), ha="center")
    return {
        "title": "Other share vs cosine threshold",
        "description": "Percentage of articles falling below each candidate threshold (labeled Other instead of being forced into a poor category match).",
        "format": "png;base64",
        "image_png_base64": fig_to_base64(fig),
        "data": {"thresholds": thresholds, "other_share_pct": shares},
    }


def visual_best_score_hist(best_scores, chosen_threshold: float):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.hist(np.asarray(best_scores), bins=50, color="#4C72B0", edgecolor="white")
    ax.axvline(chosen_threshold, color="#C44E52", linewidth=2,
               label=f"Chosen threshold ({chosen_threshold}) -> Other on the left")
    ax.set_xlabel("Best cosine similarity score")
    ax.set_ylabel("Articles")
    ax.set_title("Direct category assignment: best-score distribution")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    return {
        "title": "Best cosine score distribution",
        "description": "Histogram of each article's best category cosine score; articles left of the chosen threshold are labeled Other.",
        "format": "png;base64",
        "image_png_base64": fig_to_base64(fig),
        "data": {"chosen_threshold": float(chosen_threshold)},
    }
