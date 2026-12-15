"""
Data_Clean/utils.py
===================
Reusable helpers for Stage 2 (Data Cleaning): text normalization, URL
validation/canonicalization, date standardization, stable article IDs,
and base64-embedded chart helpers (visuals are embedded inside the
stage summary.json so that no extra visual files are created).
"""

import base64
import hashlib
import html
import io
import json
import re
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parent.parent

REQUIRED_COLUMNS = ["title", "source", "origin", "content", "time", "author", "description"]
OUTPUT_COLUMNS = ["article_id", "title", "source", "origin", "content", "time", "author", "description"]

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_SENT_RE = re.compile(r"(?<=[.!?])\s+")
# Sentences that are ads / consent / subscription boilerplate rather than article content.
_AD_SENTENCE_RE = re.compile(
    r"(subscribe|sign up|newsletter|cookie|allow and continue|advertisement|sponsored|"
    r"follow us|read more|buy now|shop now|create (your|an) account|log in to|"
    r"listen and subscribe|get the next one in your inbox|this content is provided by)",
    re.IGNORECASE,
)
_TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "fbclid", "gclid", "mc_cid", "mc_eid", "ref", "ocid", "output",
}


def load_config() -> dict:
    with open(Path(__file__).resolve().parent / "config.json", encoding="utf-8") as f:
        return json.load(f)


def resolve(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else ROOT_DIR / p


def clean_text(value) -> str:
    """Strip HTML tags/scripts, unescape entities, normalize unicode + whitespace."""
    if value is None:
        return ""
    try:
        if value is not value and value != value:  # NaN check without importing numpy
            return ""
    except Exception:
        pass
    text = str(value)
    text = html.unescape(text)
    text = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", text)
    text = _TAG_RE.sub(" ", text)
    text = text.replace("\u00a0", " ")
    text = _WS_RE.sub(" ", text).strip()
    return text


def split_sentences(text: str) -> list:
    return [s.strip() for s in _SENT_RE.split(str(text or "")) if s.strip()]


def strip_ad_sentences(text: str):
    """Remove ad/consent/subscription boilerplate sentences. Returns (text, n_removed)."""
    if not text:
        return "", 0
    parts = split_sentences(str(text))
    kept = [p for p in parts if not _AD_SENTENCE_RE.search(p)]
    removed = len(parts) - len(kept)
    return " ".join(kept).strip(), removed


def normalize_for_dedup(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", " ", str(text).lower()).strip()


def canonical_url(url: str) -> Optional[str]:
    """Return canonicalized URL or None if the URL is not a valid http(s) URL."""
    if not url:
        return None
    try:
        parsed = urlparse(str(url).strip())
    except Exception:
        return None
    if parsed.scheme not in ("http", "https") or not parsed.netloc or "." not in parsed.netloc:
        return None
    host = parsed.netloc.lower()
    query = [(k, v) for k, v in parse_qsl(parsed.query) if k.lower() not in _TRACKING_PARAMS]
    path = parsed.path.rstrip("/") or "/"
    return urlunparse((parsed.scheme.lower(), host, path, "", urlencode(query), ""))


def make_article_id(canonical_origin: str) -> str:
    """Stable, reproducible article identifier derived from the canonical URL."""
    digest = hashlib.sha1(canonical_origin.encode("utf-8")).hexdigest()[:12]
    return f"art_{digest}"


def fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def visual_missingness(missing_before: dict, missing_after: dict) -> dict:
    fields = list(missing_before.keys())
    x = range(len(fields))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    w = 0.38
    ax.bar([i - w / 2 for i in x], [missing_before[f] for f in fields], width=w, label="Before cleaning")
    ax.bar([i + w / 2 for i in x], [missing_after[f] for f in fields], width=w, label="After cleaning")
    ax.set_xticks(list(x))
    ax.set_xticklabels(fields, rotation=30, ha="right")
    ax.set_ylabel("Missing / empty (%)")
    ax.set_title("Missing-value rate by field: before vs after cleaning")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    return {
        "title": "Missing-value rate by field (before vs after cleaning)",
        "description": "Grouped bars comparing the percentage of empty values per field in the raw scraped data and in the cleaned data.",
        "format": "png;base64",
        "image_png_base64": fig_to_base64(fig),
        "data": {"before_pct": missing_before, "after_pct": missing_after},
    }


def visual_funnel(funnel: dict) -> dict:
    labels = list(funnel.keys())
    values = list(funnel.values())
    fig, ax = plt.subplots(figsize=(9, 4.6))
    bars = ax.barh(labels[::-1], values[::-1], color="#4C72B0")
    ax.set_xlabel("Records remaining")
    ax.set_title("Cleaning funnel: records remaining after each operation")
    for bar, v in zip(bars, values[::-1]):
        ax.text(v + max(values) * 0.01, bar.get_y() + bar.get_height() / 2, f"{v:,}", va="center")
    ax.set_xlim(0, max(values) * 1.18)
    ax.grid(axis="x", alpha=0.3)
    return {
        "title": "Cleaning funnel",
        "description": "Number of records remaining after each cleaning operation, from raw input to the final clean dataset.",
        "format": "png;base64",
        "image_png_base64": fig_to_base64(fig),
        "data": funnel,
    }
