"""
Clustering/label_cluster.py  (Stage 7: Cluster Labeling)
==========================================================
Assigns a concise human-readable label to every discovered cluster:
  1. Select representative articles (nearest to the cluster centroid).
  2. Ask the configured open LLM gateway (CUSTOM_LLM_* in .env, read at
     runtime, keys never stored in outputs) to name the common topic
     from titles + summaries + top TF-IDF keywords.
  3. Fall back to a deterministic keyword label if the gateway is
     unavailable, then apply any reviewed ``label_overrides`` from
     config.json (manual validation step required by the PRD).
     Finally, ``merged_categories`` in config.json maps several
     fine-grained cluster IDs onto one broader topic category
     (e.g. three sports clusters -> "Sports"); merged IDs intentionally
     share the same label. Unmerged labels are enforced unique.
"""

import re

from utils import keyword_fallback_label, llm_cluster_label


def _unique_label(label: str, used: set, top_terms: list) -> str:
    base = re.sub(r"\s+", " ", str(label)).strip()
    if base.lower() not in used:
        used.add(base.lower())
        return base
    for t in top_terms:
        term = t["term"] if isinstance(t, dict) else str(t)
        candidate = f"{base} ({term.title()})"[:60].strip()
        if candidate.lower() not in used:
            used.add(candidate.lower())
            return candidate
    candidate = f"{base} '{len(used)}'"
    used.add(candidate.lower())
    return candidate


def label_clusters(df, cluster_ids, top_terms: dict, representatives: dict, cfg: dict):
    """Return ({cluster_id: label}, methodology dict)."""
    llm_cfg = cfg.get("llm_labeling", {})
    overrides = {str(k): v for k, v in cfg.get("label_overrides", {}).items()}
    # Broader merged taxonomy: {category: [old_cluster_id, ...]} -> {old_id: category}
    merged_map = {}
    for category, old_ids in (cfg.get("merged_categories") or {}).items():
        for oid in old_ids:
            merged_map[str(oid)] = str(category)
    labels = {}
    used = set()
    providers = {}
    fallbacks = []
    applied_overrides = {}
    applied_merges = {}
    for cid in sorted(top_terms.keys()):
        terms = top_terms[cid]
        term_names = [t["term"] for t in terms]
        rep_idx = representatives.get(cid, [])
        samples = [
            (str(df.iloc[i]["title"]), str(df.iloc[i].get("summary", ""))[:300])
            for i in rep_idx
        ]
        label = None
        provider = "keyword-fallback"
        if llm_cfg.get("enabled", True):
            label, provider = llm_cluster_label(samples, term_names, llm_cfg)
        if not label:
            label = keyword_fallback_label(terms)
            fallbacks.append(int(cid))
        if str(cid) in overrides:
            applied_overrides[str(cid)] = {"from": label, "to": overrides[str(cid)]}
            label = overrides[str(cid)]
            provider = "manual_override (config.json label_overrides)"
        if str(cid) in merged_map:
            applied_merges[str(cid)] = {"from": label, "to": merged_map[str(cid)]}
            label = merged_map[str(cid)]
            provider = "merged_category_mapping (config.json merged_categories)"
            labels[int(cid)] = re.sub(r"\s+", " ", str(label)).strip()
            providers[str(cid)] = provider
            continue
        label = _unique_label(label, used, terms)
        labels[int(cid)] = label
        providers[str(cid)] = provider
    methodology = {
        "sampling": f"Top {cfg.get('label_samples_per_cluster', 5)} articles nearest each cluster centroid (titles+summaries) plus top TF-IDF keywords",
        "llm_attempted": bool(llm_cfg.get("enabled", True)),
        "providers_per_cluster": providers,
        "keyword_fallback_clusters": fallbacks,
        "manual_overrides_applied": applied_overrides,
        "merged_categories_applied": applied_merges,
        "merged_categories_config": cfg.get("merged_categories") or {},
        "manual_validation": (
            "Generated labels were reviewed against each cluster's top TF-IDF terms and "
            "representative titles/summaries; corrections, where needed, are recorded in "
            "label_overrides in Clustering/config.json and applied above."
        ),
    }
    return labels, methodology
