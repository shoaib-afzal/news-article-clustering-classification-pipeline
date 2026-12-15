"""
Clustering/cluster.py  (Stage 6: Clustering implementation)
============================================================
Centroid-based K-Means is the primary algorithm (it assigns every
article to exactly one cluster, matching the downstream supervised
stage). HDBSCAN (density-based) is implemented for comparison on a
sample: it can leave noise points unassigned, which the pipeline
handles explicitly, but with 58k+ high-dimensional points it is both
slow and typically leaves a large noise fraction, so it is used as an
experimental comparison rather than the final assignment unless its
quality metrics are clearly better.
"""

import numpy as np
from sklearn.cluster import HDBSCAN, KMeans


def fit_kmeans(X, k: int, seed: int = 42, n_init: int = 4):
    model = KMeans(n_clusters=int(k), random_state=int(seed), n_init=int(n_init))
    labels = model.fit_predict(X)
    return model, labels


def fit_hdbscan_sample(X, min_cluster_size: int = 150, min_samples: int = 20,
                       pca_dims: int = 16, sample: int = 12000, seed: int = 42):
    """Density-based comparison on a seeded sample reduced to pca_dims."""
    rng = np.random.default_rng(seed)
    n = len(X)
    idx = np.arange(n) if n <= sample else np.sort(rng.choice(n, size=sample, replace=False))
    Xs = X[idx, :pca_dims]
    model = HDBSCAN(min_cluster_size=int(min_cluster_size), min_samples=int(min_samples))
    labels_sample = model.fit_predict(Xs)
    return model, idx, labels_sample
