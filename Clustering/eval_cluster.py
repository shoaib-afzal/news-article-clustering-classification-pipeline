"""
Clustering/eval_cluster.py  (Stage 6: Clustering evaluation)
=============================================================
Internal (label-free) evaluation of clustering quality: Silhouette
score and Davies-Bouldin index computed on a seeded sample (full
58k x 64 silhouette is prohibitively slow/memory-heavy), Calinski-
Harabasz, and cluster-size distribution statistics. Numerical metrics
are always reported together with cluster-size checks, top TF-IDF
keywords and representative articles, per the PRD instruction not to
rely exclusively on numerical metrics.
"""

import numpy as np
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score


def size_stats(cluster_ids) -> dict:
    ids, counts = np.unique(np.asarray(cluster_ids), return_counts=True)
    sizes = {int(i): int(c) for i, c in zip(ids, counts)}
    vals = np.array(list(sizes.values()), dtype=float)
    return {
        "n_clusters_found": int(len(sizes)),
        "sizes": sizes,
        "min_size": int(vals.min()) if len(vals) else 0,
        "max_size": int(vals.max()) if len(vals) else 0,
        "mean_size": round(float(vals.mean()), 1) if len(vals) else 0.0,
        "std_size": round(float(vals.std()), 1) if len(vals) else 0.0,
        "noise_points_minus1": int(sizes.get(-1, 0)),
    }


def evaluate_clustering(X, cluster_ids, algorithm: str, k=None, sample: int = 8000, seed: int = 42) -> dict:
    """Silhouette/DB/CH on a seeded sample (noise -1 excluded from metrics)."""
    ids = np.asarray(cluster_ids)
    keep = ids >= 0
    Xk, idk = X[keep], ids[keep]
    rng = np.random.default_rng(seed)
    if len(Xk) > sample:
        idx = np.sort(rng.choice(len(Xk), size=sample, replace=False))
        Xs, ys = Xk[idx], idk[idx]
    else:
        Xs, ys = Xk, idk
    result = {"algorithm": algorithm, "k": (int(k) if k is not None else None)}
    uniq = np.unique(ys)
    if len(uniq) >= 2 and len(Xs) > len(uniq):
        result["silhouette_sample"] = round(float(silhouette_score(Xs, ys)), 4)
        result["davies_bouldin_sample"] = round(float(davies_bouldin_score(Xs, ys)), 4)
        result["calinski_harabasz_sample"] = round(float(calinski_harabasz_score(Xs, ys)), 2)
    else:
        result["silhouette_sample"] = None
        result["davies_bouldin_sample"] = None
        result["calinski_harabasz_sample"] = None
    result["eval_sample_size"] = int(len(Xs))
    result["size_stats"] = size_stats(ids)
    return result
