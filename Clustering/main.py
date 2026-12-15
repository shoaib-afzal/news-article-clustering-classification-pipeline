"""
Clustering/main.py  (Stages 6-7: Event clustering + direct category assignment)
================================================================================
Two separate outputs in Cluster_Data/cluster_data.csv:
  * Event grouping (existing behaviour, unchanged): K-Means over PCA
    features from Preprocessing, with a k sweep comparison and core/noise
    flagging. This is the event-cluster grouping used for display/filter
    by event; categories do NOT replace it.
  * Direct category assignment (new): every article is embedded with a
    small sentence-transformers model (title + first few sentences of
    content) and assigned directly to the best-matching of the 10 fixed
    categories by cosine similarity to embedded category descriptions
    (no cluster-then-merge). Below the configured threshold the article
    is labeled "Other". Best score and second-best category are saved.

Run:
  python Clustering/main.py                 # event sweep + final events + direct categories
  python Clustering/main.py --compare-only  # only the event k sweep
"""

import argparse
import base64
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cluster import fit_hdbscan_sample, fit_kmeans  # noqa: E402
from eval_cluster import evaluate_clustering, size_stats  # noqa: E402
from utils import (  # noqa: E402
    build_tfidf,
    fig_to_base64,
    embed_texts,
    first_sentences,
    load_config,
    load_features,
    representative_indices,
    resolve,
    top_terms_per_cluster,
    visual_best_score_hist,
    visual_cluster_sizes,
    visual_other_share,
    visual_pca_scatter,
    visual_silhouette_curve,
)
import matplotlib.pyplot as plt  # noqa: E402


def visual_category_counts(names, counts):
    order = np.argsort(counts)
    total = max(sum(counts), 1)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.barh([names[i] for i in order], [counts[i] for i in order], color="#4C72B0")
    ax.bar_label(bars, labels=[f"{counts[i]:,} ({100 * counts[i] / total:.1f}%)" for i in order], padding=4)
    ax.set_xlim(0, max(max(counts), 1) * 1.25)
    ax.set_xlabel("Articles")
    ax.set_title("Articles per category")
    return {"title": "Articles per category", "format": "png;base64",
            "description": "Direct category assignment, including Other.",
            "image_png_base64": fig_to_base64(fig),
            "data": {n: int(c) for n, c in zip(names, counts)}}


def visual_cluster_category_heatmap(cluster_ids, assigned, columns, row_labels):
    ids = np.asarray(cluster_ids)
    cids = sorted(row_labels)
    share = np.array([[np.mean(assigned[ids == c] == name) * 100 for name in columns] for c in cids])
    fig, ax = plt.subplots(figsize=(12, 9))
    image = ax.imshow(share, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(columns)), columns, rotation=45, ha="right")
    ax.set_yticks(range(len(cids)), [row_labels[c] for c in cids])
    for i in range(len(cids)):
        for j in range(len(columns)):
            if share[i, j] >= 5:
                ax.text(j, i, f"{share[i, j]:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if share[i, j] > 55 else "black")
    ax.set_title("Category mix inside each cluster (% of cluster)")
    fig.colorbar(image, ax=ax, label="% of cluster")
    return {"title": "Cluster vs category", "format": "png;base64",
            "description": "Share of each cluster assigned to each category.",
            "image_png_base64": fig_to_base64(fig),
            "data": {str(c): [round(float(v), 2) for v in share[i]] for i, c in enumerate(cids)}}


def run_sweep(df, X, cfg):
    experiments = []
    seed = int(cfg.get("seed", 42))
    sample = int(cfg.get("max_features_for_eval", 8000))
    for k in cfg.get("k_range", [8, 12, 16, 20, 24, 28, 32]):
        t0 = time.time()
        _model, labels = fit_kmeans(X, int(k), seed=seed, n_init=int(cfg.get("kmeans_n_init", 4)))
        ev = evaluate_clustering(X, labels, "kmeans", k=int(k), sample=sample, seed=seed)
        ev["runtime_seconds"] = round(time.time() - t0, 1)
        experiments.append(ev)
        print(f"[sweep] kmeans k={k} silhouette={ev['silhouette_sample']} "
              f"DB={ev['davies_bouldin_sample']} min_size={ev['size_stats']['min_size']} "
              f"max_share={ev['size_stats']['max_size']/len(X):.3f} ({ev['runtime_seconds']}s)", flush=True)
    # Density-based comparison on a seeded sample (documented in the PRD).
    try:
        t0 = time.time()
        hcfg = cfg.get("hdbscan", {})
        _model, idx, hs_sample = fit_hdbscan_sample(
            X, min_cluster_size=int(hcfg.get("min_cluster_size", 150)),
            min_samples=int(hcfg.get("min_samples", 20)),
            pca_dims=int(hcfg.get("pca_dims_for_hdbscan", 16)),
            sample=int(hcfg.get("sample_for_hdbscan", 12000)), seed=seed)
        ev = evaluate_clustering(X[idx], hs_sample, "hdbscan_sample", k=None, sample=sample, seed=seed)
        ev["runtime_seconds"] = round(time.time() - t0, 1)
        ev["sample_scope"] = f"HDBSCAN fitted on seeded sample of {len(idx):,} articles, PCA dims={hcfg.get('pca_dims_for_hdbscan', 16)}"
        experiments.append(ev)
        print(f"[sweep] hdbscan(sample) clusters={ev['size_stats']['n_clusters_found']} "
              f"noise={ev['size_stats']['noise_points_minus1']} silhouette={ev['silhouette_sample']}", flush=True)
    except Exception as exc:
        experiments.append({"algorithm": "hdbscan_sample", "error": str(exc)})
        print(f"[sweep] hdbscan comparison failed: {exc}", flush=True)
    return experiments


def select_k(experiments, cfg, n_rows):
    min_size = int(cfg.get("min_cluster_size_for_k_selection", 250))
    max_share = float(cfg.get("max_cluster_share_for_k_selection", 0.3))
    cands = [e for e in experiments if e.get("algorithm") == "kmeans" and e.get("silhouette_sample") is not None
             and e["size_stats"]["min_size"] >= min_size
             and e["size_stats"]["max_size"] / max(n_rows, 1) <= max_share]
    pool = cands or [e for e in experiments if e.get("algorithm") == "kmeans" and e.get("silhouette_sample") is not None]
    best = max(pool, key=lambda e: e["silhouette_sample"])
    return int(best["k"]), f"Highest silhouette ({best['silhouette_sample']}) among k with min_cluster_size>={min_size} and max_cluster_share<={max_share}"


def main():
    parser = argparse.ArgumentParser(description="Stages 6-7: clustering + labeling")
    parser.add_argument("--compare-only", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    seed = int(cfg.get("seed", 42))
    df, X, pca_cols = load_features(resolve(cfg["processed_csv"]))
    print(f"[cluster] rows={len(df):,} features={X.shape}", flush=True)

    experiments = run_sweep(df, X, cfg)
    if args.compare_only:
        print(json.dumps(experiments, indent=2)[:4000])
        return

    if cfg.get("final_k"):
        final_k = int(cfg["final_k"])
        reason = "final_k set explicitly in Clustering/config.json after reviewing the sweep and cluster contents"
    else:
        final_k, reason = select_k(experiments, cfg, len(df))
    print(f"[cluster] final: KMeans k={final_k} ({reason})", flush=True)

    _model, cluster_ids = fit_kmeans(X, final_k, seed=seed, n_init=int(cfg.get("kmeans_n_init", 4)))
    eval_before_noise = evaluate_clustering(X, cluster_ids, "kmeans", k=final_k,
                                            sample=int(cfg.get("max_features_for_eval", 8000)), seed=seed)

    # --- Complete noise removal: keep only unambiguous core articles ---------------
    noise_cfg = cfg.get("noise_removal", {}) or {}
    noise_stats = {"enabled": bool(noise_cfg.get("enabled", False))}
    n_before_noise = int(len(df))
    if noise_stats["enabled"]:
        keep_pct = float(noise_cfg.get("keep_distance_percentile", 70))
        min_margin = float(noise_cfg.get("min_margin_ratio", 1.05))
        centroids = _model.cluster_centers_
        cluster_ids_arr = np.asarray(cluster_ids)
        d_own = np.linalg.norm(X - centroids[cluster_ids_arr], axis=1)
        margin = np.full(len(X), np.inf)
        for s in range(0, len(X), 8000):
            D = np.linalg.norm(X[s:s + 8000, None, :] - centroids[None, :, :], axis=2)
            part = np.partition(D, 1, axis=1)
            margin[s:s + 8000] = part[:, 1] / np.maximum(part[:, 0], 1e-12)
        fail_dist = np.zeros(len(X), dtype=bool)
        thresholds = {}
        for cid in sorted(set(cluster_ids_arr.tolist())):
            idx = np.where(cluster_ids_arr == cid)[0]
            thr = float(np.percentile(d_own[idx], keep_pct))
            thresholds[str(int(cid))] = round(thr, 6)
            fail_dist[idx] = d_own[idx] > thr
        fail_margin = margin < min_margin
        core_mask = (~fail_dist) & (~fail_margin)
        per_cluster = {}
        for cid in sorted(set(cluster_ids_arr.tolist())):
            m = cluster_ids_arr == cid
            per_cluster[str(int(cid))] = {
                "n_before": int(m.sum()),
                "removed_far": int((fail_dist & m).sum()),
                "removed_ambiguous_margin": int((fail_margin & m).sum()),
                "removed_both": int((fail_dist & fail_margin & m).sum()),
                "removed_total": int(((fail_dist | fail_margin) & m).sum()),
                "n_after_core": int((core_mask & m).sum()),
            }
        noise_stats.update({
            "keep_distance_percentile": keep_pct,
            "min_margin_ratio": min_margin,
            "distance_thresholds_per_cluster": thresholds,
            "removed_per_cluster": per_cluster,
            "removed_total": int((~core_mask).sum()),
            "kept_core_total": int(core_mask.sum()),
            "criterion": noise_cfg.get("criterion", ""),
        })
        print(f"[noise] event-noise articles={int((~core_mask).sum()):,} core articles={int(core_mask.sum()):,} "
              f"(rows kept; flagged via is_event_core, categories are assigned to every article)", flush=True)
    else:
        core_mask = np.ones(len(df), dtype=bool)

    final_eval = evaluate_clustering(X[core_mask], cluster_ids[core_mask], "kmeans", k=final_k,
                                     sample=int(cfg.get("max_features_for_eval", 8000)), seed=seed)

    # Event-cluster keywords (unchanged helper; descriptive only, not the category)
    texts = (df["title"].astype(str) + ". " + df["summary"].fillna("").astype(str)).tolist()
    vec, tfidf_mat = build_tfidf(texts, max_features=int(cfg.get("tfidf_max_features", 4000)))
    top_terms = top_terms_per_cluster(tfidf_mat, vec.get_feature_names_out(), cluster_ids,
                                      top_n=int(cfg.get("label_top_terms", 10)))
    reps = representative_indices(X, cluster_ids, n_per_cluster=int(cfg.get("label_samples_per_cluster", 5)))

    # --- Direct category assignment (independent of event clusters) ----------------
    cat_cfg = cfg.get("category_assignment", {}) or {}
    categories = list(cat_cfg["category_descriptions"].keys())
    other_label = str(cat_cfg.get("other_label", "Other"))
    chosen_threshold = float(cat_cfg.get("chosen_threshold", 0.2))
    n_sent = int(cat_cfg.get("first_sentences", 3))
    clean_map = {}
    clean_path = resolve(cfg.get("clean_csv", "Clean_Data/clean_data.csv"))
    if clean_path.exists():
        clean_df = pd.read_csv(clean_path, usecols=["article_id", "title", "content"], low_memory=False).fillna("")
        clean_map = dict(zip(clean_df["article_id"].astype(str),
                             zip(clean_df["title"].astype(str), clean_df["content"].astype(str))))
    article_texts = []
    for _i, row in df.iterrows():
        aid = str(row["article_id"])
        title, content = clean_map.get(aid, (str(row["title"]), str(row["content"] or "")))
        article_texts.append(f"{title.strip()}. {first_sentences(content, n_sent)}".strip(". "))
    print(f"[category] embedding {len(article_texts):,} articles (title + first {n_sent} sentences) "
          f"with {cat_cfg.get('embedding_model')} ...", flush=True)
    t_cat0 = time.time()
    cache_npz = Path(str(cat_cfg.get("embedding_cache_npz", ""))).expanduser() if cat_cfg.get("embedding_cache_npz") else None
    article_ids_list = df["article_id"].astype(str).tolist()
    # Cache key covers the model and the exact article text, so edits force re-embedding.
    cache_key = hashlib.sha256(
        json.dumps([cat_cfg.get("embedding_model"), article_texts]).encode("utf-8")).hexdigest()
    article_emb = None
    if cache_npz is not None and cache_npz.exists():
        try:
            cached = np.load(cache_npz, allow_pickle=True)
            if (list(cached["article_ids"]) == article_ids_list
                    and "cache_key" in cached.files and str(cached["cache_key"]) == cache_key):
                article_emb = cached["embeddings"]
                print(f"[category] loaded cached article embeddings from {cache_npz}", flush=True)
        except Exception as exc:
            print(f"[category] embedding cache unusable ({exc}); re-embedding", flush=True)
    if article_emb is None:
        article_emb = embed_texts(article_texts, cat_cfg["embedding_model"],
                                  batch_size=int(cat_cfg.get("batch_size", 128)))
        if cache_npz is not None:
            try:
                cache_npz.parent.mkdir(parents=True, exist_ok=True)
                np.savez(cache_npz, article_ids=np.array(article_ids_list), embeddings=article_emb,
                         cache_key=np.array(cache_key))
                print(f"[category] cached article embeddings to {cache_npz}", flush=True)
            except Exception as exc:
                print(f"[category] could not write embedding cache ({exc})", flush=True)
    # Each category may have several descriptions; an article's score for a category
    # is its best match among them.
    descs = [[v] if isinstance(v, str) else list(v) for v in cat_cfg["category_descriptions"].values()]
    desc_emb = embed_texts([d for group in descs for d in group],
                           cat_cfg["embedding_model"], batch_size=32)
    sims = np.asarray(article_emb) @ np.asarray(desc_emb).T
    starts = np.cumsum([0] + [len(g) for g in descs[:-1]])
    cat_sims = np.maximum.reduceat(sims, starts, axis=1)  # (n_articles, n_categories)
    rows = np.arange(len(cat_sims))
    order = np.argsort(-cat_sims, axis=1)
    best_idx, second_idx = order[:, 0], order[:, 1]
    best_score, second_score = cat_sims[rows, best_idx], cat_sims[rows, second_idx]
    best_cat = [categories[i] for i in best_idx]
    second_cat = [categories[i] for i in second_idx]
    assigned = [best_cat[i] if best_score[i] >= chosen_threshold else other_label for i in range(len(df))]

    sweep = []
    print("[category] threshold sweep (share labeled Other):", flush=True)
    for thr in cat_cfg.get("thresholds", [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]):
        other_share = float(np.mean(best_score < float(thr)) * 100)
        counts_thr = {c: int(np.sum((np.array(best_cat) == c) & (best_score >= float(thr)))) for c in categories}
        sweep.append({"threshold": float(thr), "other_share_pct": round(other_share, 3),
                      "other_count": int(np.sum(best_score < float(thr))), "category_counts_if_applied": counts_thr})
        print(f"[category] threshold={thr}: Other {other_share:.2f}% ({int(np.sum(best_score < float(thr))):,} articles)", flush=True)

    rng_samp = np.random.default_rng(seed)
    def _sample_records(mask, n):
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return []
        pick = idx if len(idx) <= n else rng_samp.choice(idx, size=n, replace=False)
        return [{"article_id": str(df.iloc[i]["article_id"]), "title": str(df.iloc[i]["title"])[:160],
                 "best_category": best_cat[i], "best_score": round(float(best_score[i]), 4),
                 "second_best_category": second_cat[i], "second_best_score": round(float(second_score[i]), 4)}
                for i in sorted(int(x) for x in pick)]

    assigned_arr = np.array(assigned)
    inspection_samples = {"Other": _sample_records(assigned_arr == other_label, 30)}
    for c in categories:
        inspection_samples[c] = _sample_records(assigned_arr == c, 10)
    print(f"[category] chosen threshold={chosen_threshold}: Other={inspection_samples['Other'].__len__()} sampled; "
          f"category counts={ {c: int((assigned_arr == c).sum()) for c in categories} }", flush=True)
    for rec in inspection_samples["Other"][:30]:
        print(f"[category][Other-sample] {rec['title'][:100]} | best={rec['best_category']} {rec['best_score']} "
              f"second={rec['second_best_category']} {rec['second_best_score']}", flush=True)

    category_stats = {
        "method": "Direct assignment: embed several descriptions per category and the article (title + first sentences), assign highest cosine similarity category; below chosen_threshold label Other. No cluster-then-merge for categories.",
        "embedding_model": cat_cfg.get("embedding_model"),
        "article_text": f"title + first {n_sent} sentences of content (latest Clean_Data content by article_id, processed fallback)",
        "categories": categories,
        "category_descriptions": cat_cfg.get("category_descriptions"),
        "chosen_threshold": chosen_threshold,
        "other_count": int((assigned_arr == other_label).sum()),
        "other_share_pct": round(float(np.mean(assigned_arr == other_label) * 100), 3) if len(df) else 0.0,
        "category_counts_at_chosen_threshold": {c: int((assigned_arr == c).sum()) for c in categories},
        "threshold_sweep": sweep,
        "runtime_seconds": round(time.time() - t_cat0, 1),
        "inspection_samples": inspection_samples,
    }

    sizes = size_stats(cluster_ids)["sizes"]
    event_labels = {cid: f"event {cid}" for cid in sizes}
    cluster_info = {}
    for cid in sorted(set(int(c) for c in cluster_ids)):
        in_cluster = np.asarray(cluster_ids) == cid
        cat_counts = {}
        for c in categories + [other_label]:
            cat_counts[c] = int(np.sum(in_cluster & (assigned_arr == c)))
        cluster_info[str(cid)] = {
            "event_cluster_id": int(cid),
            "size_total": int(sizes.get(cid, 0)),
            "size_core": int(np.sum(in_cluster & core_mask)),
            "share_pct": round(100.0 * sizes.get(cid, 0) / max(len(df), 1), 2),
            "top_tfidf_terms": top_terms.get(cid, []),
            "category_counts_within_event_cluster": cat_counts,
            "representative_articles": [
                {"article_id": str(df.iloc[i]["article_id"]), "title": str(df.iloc[i]["title"]),
                 "summary": str(df.iloc[i].get("summary", ""))[:300]}
                for i in reps.get(cid, [])
            ],
        }
        print(f"[event] cluster {cid}: n={sizes.get(cid,0):,} core={int(np.sum(in_cluster & core_mask)):,} "
              f"terms={[t['term'] for t in top_terms.get(cid, [])[:4]]}", flush=True)

    out = df.copy()
    for c in pca_cols:
        out = out.drop(columns=[c])
    out["event_cluster_id"] = [int(c) for c in cluster_ids]
    out["is_event_core"] = [bool(v) for v in core_mask]
    out["category"] = assigned
    out["best_score"] = [round(float(v), 6) for v in best_score]
    out["second_best_category"] = second_cat
    out["second_best_score"] = [round(float(v), 6) for v in second_score]
    out_cols = ["article_id", "title", "source", "origin", "content", "time", "author",
                "description", "summary", "event_cluster_id", "is_event_core",
                "category", "best_score", "second_best_category", "second_best_score"]
    out = out[[c for c in out_cols if c in out.columns]]
    cluster_path = resolve(cfg["cluster_csv"])
    cluster_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(cluster_path, index=False, encoding="utf-8")
    print(f"[done] wrote {cluster_path} rows={len(out):,}", flush=True)

    # Evaluation sample: 100 random articles with empty true_category for manual filling.
    eval_path = resolve(cat_cfg.get("evaluation_sample_path", "Cluster_Data/evaluation_sample_100.csv"))
    n_eval = int(cat_cfg.get("evaluation_sample_size", 100))
    eval_idx = rng_samp.choice(len(df), size=min(n_eval, len(df)), replace=False)
    # If hand labels already exist, keep the same articles and labels so runs are comparable.
    hand_labels = {}
    if eval_path.exists():
        old_eval = pd.read_csv(eval_path, dtype=str).fillna("")
        if old_eval["true_category"].str.strip().any():
            shutil.copy(eval_path, eval_path.with_name(eval_path.stem + "_backup.csv"))
            hand_labels = dict(zip(old_eval["article_id"], old_eval["true_category"]))
            position = {aid: i for i, aid in enumerate(article_ids_list)}
            eval_idx = [position[a] for a in hand_labels if a in position]
            print(f"[eval] kept {len(eval_idx)} of {len(hand_labels)} previously sampled articles "
                  f"with their true_category", flush=True)
    eval_df = pd.DataFrame({
        "article_id": [str(df.iloc[i]["article_id"]) for i in eval_idx],
        "title": [str(df.iloc[i]["title"]) for i in eval_idx],
        "text_title_plus_first_sentences": [article_texts[i] for i in eval_idx],
        "category": [assigned[i] for i in eval_idx],
        "best_score": [round(float(best_score[i]), 6) for i in eval_idx],
        "second_best_category": [second_cat[i] for i in eval_idx],
        "second_best_score": [round(float(second_score[i]), 6) for i in eval_idx],
        "true_category": [hand_labels.get(article_ids_list[i], "") for i in eval_idx],
    })
    eval_df.to_csv(eval_path, index=False, encoding="utf-8")
    print(f"[done] wrote evaluation sample ({len(eval_df)} rows) -> {eval_path}", flush=True)

    event_labels = {cid: ", ".join(t["term"] for t in top_terms.get(cid, [])[:3]) for cid in sizes}
    names = categories + [other_label]
    visuals = [visual_category_counts(names, [int((assigned_arr == c).sum()) for c in names]),
               visual_cluster_category_heatmap(cluster_ids, assigned_arr, names,
                                               {c: f"{c}: {event_labels[c]}" for c in sizes}),
               visual_cluster_sizes(sizes, event_labels),
               visual_pca_scatter(X, cluster_ids, event_labels, seed=seed),
               visual_other_share(sweep),
               visual_best_score_hist(best_score, chosen_threshold)]
    sil_visual = visual_silhouette_curve(experiments)
    if sil_visual:
        visuals.append(sil_visual)

    # Also save every chart as a PNG for the report and slides.
    chart_dir = resolve(cfg["summary_json"]).parent / "visuals"
    chart_dir.mkdir(parents=True, exist_ok=True)
    for visual in visuals:
        file_name = "".join(ch if ch.isalnum() else "_" for ch in visual["title"].lower())
        (chart_dir / f"{file_name}.png").write_bytes(base64.b64decode(visual["image_png_base64"]))
    print(f"[done] wrote {len(visuals)} charts -> {chart_dir}", flush=True)

    summary = {
        "stage": "Stages 6-7: Event clustering (separate) + direct category assignment",
        "input_file": cfg["processed_csv"],
        "category_input_file": cfg.get("clean_csv", "Clean_Data/clean_data.csv"),
        "output_file": cfg["cluster_csv"],
        "feature_columns_used_for_events": pca_cols,
        "n_articles": int(len(df)),
        "articles_with_category_or_other": int(len(df)),
        "event_core_articles": int(np.sum(core_mask)),
        "event_noise_flagged_articles": int(np.sum(~core_mask)),
        "noise_removal": noise_stats,
        "final_algorithm": "kmeans event grouping (centroid-based; HDBSCAN compared on a sample, see experiments). Categories are assigned directly by cosine similarity and do not replace event clusters.",
        "final_k": int(final_k),
        "final_k_selection_reason": reason,
        "final_metrics_event_core": final_eval,
        "metrics_before_noise_flagging": eval_before_noise,
        "experiments": experiments,
        "event_clusters": cluster_info,
        "category_assignment": category_stats,
        "evaluation_sample_file": cat_cfg.get("evaluation_sample_path"),
        "noise_handling": (
            f"{noise_cfg.get('criterion', '')} Counts per event cluster are in noise_removal."
            if noise_stats["enabled"] else "Event-noise flagging disabled; all articles are event-core."
        ),
        "evaluation_note": "Event metrics are internal (silhouette/DB/CH on a seeded sample). Category quality must be judged from the threshold sweep, Other/category inspection samples in category_assignment, and the manually filled evaluation_sample_100.csv via Clustering/evaluate_categories.py.",
        "config": cfg,
        "visuals": visuals,
    }
    summary_path = resolve(cfg["summary_json"])
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[done] wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
