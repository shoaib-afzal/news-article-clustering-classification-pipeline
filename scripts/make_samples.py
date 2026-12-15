#!/usr/bin/env python3
"""Create small, stratified sample CSVs from the original datasets.

Original datasets (tens of MB each) are never committed to git. This script
writes samples under ``samples/`` mirroring the stage folders:

* Stages 1-6/7 (scraped -> clean -> processed -> clustered) share one cohort
  of article_ids, stratified by cluster category, so the same articles can be
  traced through every stage. Scraped rows are matched to the cohort with
  the same canonical-URL + article_id rule used by ``Data_Clean``.
* Train-Test samples are stratified by label within each split file.

Stdlib only. Usage:  python3 scripts/make_samples.py [--cohort 500]
"""
import argparse
import csv
import hashlib
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
_TRACKING = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
             "fbclid", "gclid", "mc_cid", "mc_eid", "ref", "ocid", "output"}


def canonical_url(url):
    if not url:
        return None
    try:
        p = urlparse(str(url).strip())
    except Exception:
        return None
    if p.scheme not in ("http", "https") or not p.netloc or "." not in p.netloc:
        return None
    q = [(k, v) for k, v in parse_qsl(p.query) if k.lower() not in _TRACKING]
    return urlunparse((p.scheme.lower(), p.netloc.lower(), p.path.rstrip("/") or "/", "", urlencode(q), ""))


def make_article_id(canonical):
    return "art_" + hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:12]


def read_csv(path):
    with open(path, newline="", encoding="utf-8", errors="ignore") as f:
        r = csv.DictReader(f)
        return r.fieldnames, list(r)


def write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return path.stat().st_size


def stratified_ids(rows, key, total, rng):
    """Proportional stratified sample of ids (largest-remainder allocation)."""
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r["article_id"])
    n = len(rows)
    alloc, remainders = {}, []
    for k, ids in groups.items():
        exact = total * len(ids) / n
        alloc[k] = int(exact)
        remainders.append((exact - alloc[k], k))
    for _, k in sorted(remainders, reverse=True):
        if sum(alloc.values()) >= total:
            break
        alloc[k] += 1
    chosen = set()
    for k, ids in groups.items():
        pool = list(ids)
        rng.shuffle(pool)
        chosen.update(pool[: alloc[k]])
    return chosen, alloc


def equal_per_class(rows, key, per_class, rng):
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    out = []
    for k in sorted(groups):
        pool = list(groups[k])
        rng.shuffle(pool)
        out.extend(pool[:per_class])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", type=int, default=500, help="cohort size for stages 1-7")
    args = ap.parse_args()
    rng = random.Random(SEED)
    report = []

    # Cohort: stratified by category from the clustered dataset.
    _, cluster_rows = read_csv(ROOT / "Cluster_Data/cluster_data.csv")
    cohort, alloc = stratified_ids(cluster_rows, "category", args.cohort, rng)
    print(f"Cohort ({len(cohort)} ids) by category: {alloc}")

    stages = [
        ("Clean_Data/clean_data.csv", "samples/Clean_Data/clean_data_sample.csv"),
        ("Processed_Data/processed_data.csv", "samples/Processed_Data/processed_data_sample.csv"),
        ("Cluster_Data/cluster_data.csv", "samples/Cluster_Data/cluster_data_sample.csv"),
    ]
    for src, dst in stages:
        fields, rows = read_csv(ROOT / src)
        sample = [r for r in rows if r["article_id"] in cohort]  # original order
        size = write_csv(ROOT / dst, fields, sample)
        report.append((dst, len(rows), len(sample), size))
        print(f"{dst}: {len(sample)}/{len(rows)} rows, {size/1024:.0f} KiB")
        assert len(sample) == len(cohort), f"{src}: expected cohort ids, got {len(sample)}"

    # Stage 1: scraped rows matched to cohort via canonical URL -> article_id.
    fields, scraped = read_csv(ROOT / "Scraper_Data/scrapped_data.csv")
    seen, matched = set(), []
    for r in scraped:
        canon = canonical_url(r.get("origin", ""))
        if not canon:
            continue
        aid = make_article_id(canon)
        if aid in cohort and aid not in seen:
            seen.add(aid)
            matched.append(r)
    size = write_csv(ROOT / "samples/Scraper_Data/scrapped_data_sample.csv", fields, matched)
    report.append(("samples/Scraper_Data/scrapped_data_sample.csv", len(scraped), len(matched), size))
    print(f"samples/Scraper_Data/scrapped_data_sample.csv: {len(matched)}/{len(scraped)} rows, {size/1024:.0f} KiB")

    # Stage 8 prep: equal-per-class samples inside each split.
    for split, per_class in [("train", 20), ("val", 5), ("test", 5)]:
        fields, rows = read_csv(ROOT / f"Train-Test_Data/{split}.csv")
        sample = equal_per_class(rows, "label", per_class, rng)
        dst = f"samples/Train-Test_Data/{split}_sample.csv"
        size = write_csv(ROOT / dst, fields, sample)
        report.append((dst, len(rows), len(sample), size))
        print(f"{dst}: {len(sample)}/{len(rows)} rows, {size/1024:.0f} KiB")

    lines = ["# Sample datasets", "",
             "Small samples only — the original datasets are git-ignored and are NOT in this repo.",
             "Regenerate with: `python3 scripts/make_samples.py` (seed 42).", "",
             "| Sample file | Rows sampled | Rows in original | Size |", "|---|---|---|---|"]
    for dst, orig, got, size in report:
        lines.append(f"| `{dst}` | {got} | {orig:,} | {size/1024:.0f} KiB |")
    lines += ["",
              "Stages 1-7 samples share one cohort of `article_id`s (stratified by cluster",
              "category, seed 42), so articles can be traced scraped -> clean -> processed ->",
              "clustered. Train/Test/Val samples are stratified by `label` (20/5/5 per class).",
              "Column schemas are identical to the original files.", ""]
    (ROOT / "samples/README.md").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote samples/README.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
