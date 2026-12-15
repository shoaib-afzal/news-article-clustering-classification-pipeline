"""
Data_Clean/main.py  (Stage 2: Data Cleaning)
============================================
Reads Scraper_Data/scrapped_data.csv and writes Clean_Data/clean_data.csv
plus Clean_Data/summary.json (counts, operations, embedded visuals).

Cleaning operations, in order:
  1. Normalize text (HTML/entity/unicode/whitespace), validate URLs.
  2. Fill missing content from description (and vice versa).
  3. Drop records with missing title/source/origin/content, titles that
     are too short, or content that is too short/empty/corrupted.
  4. Standardize publication times to ISO-8601 UTC (unparseable times are
     kept as empty and counted; time is metadata, not a downstream input).
  5. Deduplicate by canonical origin URL, then by normalized title.
  6. Assign a stable article_id derived from the canonical URL.

Run:  python Data_Clean/main.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

from utils import (  # noqa: E402
    OUTPUT_COLUMNS,
    REQUIRED_COLUMNS,
    canonical_url,
    clean_text,
    load_config,
    make_article_id,
    normalize_for_dedup,
    resolve,
    split_sentences,
    strip_ad_sentences,
    visual_funnel,
    visual_missingness,
)


def missing_pct(df: pd.DataFrame) -> dict:
    out = {}
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            out[col] = 100.0
            continue
        empty = df[col].isna() | (df[col].astype(str).str.strip().isin(["", "nan", "None", "NaT"]))
        out[col] = round(float(empty.mean() * 100), 3) if len(df) else 0.0
    return out


def main() -> None:
    cfg = load_config()
    in_path = resolve(cfg["input_csv"])
    out_path = resolve(cfg["output_csv"])
    summary_path = resolve(cfg["summary_json"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(in_path, low_memory=False, dtype=str, keep_default_na=False)
    records_received = len(raw)
    missing_before = missing_pct(raw)
    funnel = {"Raw records received": records_received}
    removed = {}

    for col in REQUIRED_COLUMNS:
        if col not in raw.columns:
            raw[col] = ""

    df = raw.copy()
    # --- 1. Normalize text fields -------------------------------------------------
    for col in ["title", "source", "content", "author", "description"]:
        df[col] = df[col].map(clean_text)
    df["origin"] = df["origin"].map(clean_text)

    # --- 2. Fill missing content/description from each other ----------------------
    no_content = df["content"] == ""
    filled_from_desc = int((no_content & (df["description"] != "")).sum())
    df.loc[no_content, "content"] = df.loc[no_content, "description"]
    no_desc = df["description"] == ""
    df.loc[no_desc, "description"] = df.loc[no_desc, "content"]

    # --- 2b. Remove ad / consent / subscription boilerplate sentences -------------
    ad_sentences_removed = 0
    ad_articles_affected = 0
    for col in ("content", "description"):
        cleaned = df[col].map(strip_ad_sentences)
        ad_sentences_removed += int(sum(n for _, n in cleaned))
        ad_articles_affected += int(sum(1 for _, n in cleaned if n > 0))
        df[col] = [t for t, _ in cleaned]
    print(f"[clean] ad/boilerplate sentences removed: {ad_sentences_removed:,} "
          f"across {ad_articles_affected:,} article-fields")

    # --- 2c. Remove sentences repeated verbatim across many articles (boilerplate) -
    from collections import Counter

    sentence_counter = Counter()
    for text in df["content"]:
        sentence_counter.update({s.lower() for s in split_sentences(text) if len(s) > 25})
    min_freq = int(cfg.get("boilerplate_min_sentence_freq", 20))
    boilerplate_set = {s for s, c in sentence_counter.items() if c >= min_freq}
    boilerplate_sentences_removed = 0
    boilerplate_articles_affected = 0
    if boilerplate_set:
        def _strip_repeated(text):
            parts = split_sentences(text)
            kept = [p for p in parts if p.lower() not in boilerplate_set]
            return " ".join(kept).strip(), len(parts) - len(kept)

        cleaned = df["content"].map(_strip_repeated)
        boilerplate_sentences_removed = int(sum(n for _, n in cleaned))
        boilerplate_articles_affected = int(sum(1 for _, n in cleaned if n > 0))
        df["content"] = [t for t, _ in cleaned]
    print(f"[clean] repeated-boilerplate sentences (freq>={min_freq}, {len(boilerplate_set):,} distinct) "
          f"removed: {boilerplate_sentences_removed:,} across {boilerplate_articles_affected:,} articles")

    # --- 3. Drop insufficient / invalid records -----------------------------------
    def drop(mask, key):
        nonlocal df
        n = int(mask.sum())
        removed[key] = n
        print(f"[clean] removed {n:,} records: {key.replace('_', ' ')}")
        if n:
            df = df.loc[~mask].copy()
        funnel[f"After removing {key.replace('_', ' ')} ({n:,} removed)"] = len(df)

    drop((df["title"] == "") | (df["source"] == "") | (df["origin"] == "") | (df["content"] == ""),
         "records_missing_required_fields")
    drop(df["title"].str.len() < int(cfg["min_title_chars"]), "titles_too_short")
    word_counts = df["content"].str.split().str.len().fillna(0)
    drop((df["content"].str.len() < int(cfg["min_content_chars"])) | (word_counts < int(cfg["min_content_words"])),
         "content_too_short_or_corrupted")

    df["_canonical"] = df["origin"].map(canonical_url)
    drop(df["_canonical"].isna(), "invalid_urls")
    df["origin"] = df["_canonical"]

    # --- 4. Standardize dates ------------------------------------------------------
    parsed_time = pd.to_datetime(df["time"], utc=True, errors="coerce")
    unparseable_time = int(parsed_time.isna().sum())
    df["_parsed_time"] = parsed_time
    df["time"] = parsed_time.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    df["time"] = df["time"].fillna("")

    # --- 5. Deduplicate -------------------------------------------------------------
    before = len(df)
    df["_content_len"] = df["content"].str.len()
    df = (df.sort_values("_content_len", ascending=False)
            .drop_duplicates(subset=["_canonical"], keep="first"))
    dup_by_origin = before - len(df)
    print(f"[clean] removed {dup_by_origin:,} records: duplicate urls")
    funnel[f"After removing duplicates by URL ({dup_by_origin:,} removed)"] = len(df)

    before = len(df)
    df["_title_norm"] = df["title"].map(normalize_for_dedup)
    df = (df.sort_values("_content_len", ascending=False)
            .drop_duplicates(subset=["_title_norm"], keep="first"))
    dup_by_title = before - len(df)
    print(f"[clean] removed {dup_by_title:,} records: duplicate titles")
    removed["duplicate_urls"] = int(dup_by_origin)
    removed["duplicate_titles"] = int(dup_by_title)
    funnel[f"After removing duplicates by title ({dup_by_title:,} removed)"] = len(df)

    # --- 6. Stable IDs + final ordering ---------------------------------------------
    df["article_id"] = df["_canonical"].map(make_article_id)
    df = df.sort_values(by=["_parsed_time", "title"], na_position="last", kind="mergesort")
    df = df[OUTPUT_COLUMNS].reset_index(drop=True)
    df.to_csv(out_path, index=False, encoding="utf-8")

    missing_after = missing_pct(df.rename(columns={c: c for c in REQUIRED_COLUMNS}))
    date_min = str(df["time"].min()) if len(df) else ""
    date_max = str(df["time"].max()) if len(df) else ""

    summary = {
        "stage": "Stage 2: Data Cleaning",
        "input_file": str(in_path.relative_to(Path(__file__).resolve().parent.parent)) if in_path.is_relative_to(Path(__file__).resolve().parent.parent) else str(in_path),
        "output_file": cfg["output_csv"],
        "records_received": int(records_received),
        "valid_records_remaining": int(len(df)),
        "records_removed_total": int(records_received - len(df)),
        "removed_breakdown": removed,
        "duplicates_identified": int(dup_by_origin + dup_by_title),
        "ad_boilerplate_sentences_removed": int(ad_sentences_removed),
        "ad_boilerplate_article_fields_affected": int(ad_articles_affected),
        "repeated_boilerplate_min_freq": int(min_freq),
        "repeated_boilerplate_distinct_sentences": int(len(boilerplate_set)),
        "repeated_boilerplate_sentences_removed": int(boilerplate_sentences_removed),
        "repeated_boilerplate_articles_affected": int(boilerplate_articles_affected),
        "content_filled_from_description": filled_from_desc,
        "unparseable_times_kept_empty": unparseable_time,
        "records_with_missing_fields_before_pct": missing_before,
        "records_with_missing_fields_after_pct": missing_after,
        "missing_fields_after_counts": {
            c: int((df[c].astype(str).str.strip() == "").sum()) for c in REQUIRED_COLUMNS
        },
        "unique_sources": int(df["source"].nunique()),
        "date_range_utc": {"min": date_min, "max": date_max},
        "cleaning_operations": [
            "HTML tag/script/style removal and HTML-entity unescaping",
            "Unicode normalization and whitespace collapsing for all text fields",
            "Content filled from description where content was missing (and vice versa)",
            "Removed ad/consent/subscription boilerplate sentences (subscribe, sign up, cookies, allow-and-continue, etc.)",
            f"Removed sentences repeated verbatim in >= {min_freq} articles (repeated boilerplate)",
            "Removed records missing title/source/origin/content",
            f"Removed titles shorter than {cfg['min_title_chars']} characters",
            f"Removed content shorter than {cfg['min_content_chars']} characters or {cfg['min_content_words']} words",
            "Validated URLs (http/https with domain) and canonicalized them "
            "(lowercase host, tracking parameters removed, trailing slash normalized)",
            "Standardized publication times to ISO-8601 UTC; unparseable times kept empty and counted",
            "Deduplicated by canonical URL, then by normalized title (longest content kept)",
            "Assigned stable article_id = 'art_' + sha1(canonical_url)[:12]",
            "Sorted by publication time, then title, for reproducibility",
        ],
        "config": cfg,
        "visuals": [
            visual_funnel({k: int(v) for k, v in funnel.items()}),
            visual_missingness(missing_before, missing_after),
        ],
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("Removed per reason:")
    for k, v in removed.items():
        print(f"  - {k.replace('_', ' ')}: {v:,}")
    print(f"Received {records_received:,} -> cleaned {len(df):,} "
          f"(removed {records_received - len(df):,}; dup URLs {dup_by_origin:,}, dup titles {dup_by_title:,})")
    print(f"Wrote {out_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
