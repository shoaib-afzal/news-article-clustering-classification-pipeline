"""
Scraping/utils.py
=================
Shared utilities for the Scraping module:
- Path & config resolution
- URL validation & canonicalization
- Thread-safe robots.txt compliance cache
- Per-domain rate limiter
- HTML text normalization
- Incremental CSV persistence & scraping summary JSON generation
"""

import csv
import html
import json
import logging
import os
import re
import threading
import time
import urllib.parse
import urllib.robotparser
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent

SCRAPED_COLUMNS = [
    "Title",
    "Source",
    "Origin",
    "Content",
    "Time",
    "Author",
    "Description",
]

URL_REGEX = re.compile(
    r"^https?://"
    r"(?:(?:[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?\.)+[A-Z]{2,12}\.?|"
    r"localhost|\d{1,3}(?:\.\d{1,3}){3})"
    r"(?::\d+)?(?:/?|[/?]\S+)$",
    re.IGNORECASE,
)

WHITESPACE_RE = re.compile(r"\s+")
TAG_RE = re.compile(r"<[^>]+>")
TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "fbclid", "gclid", "mc_cid", "mc_eid", "ref", "ocid",
}


def setup_logger(name: str = "scraping") -> logging.Logger:
    """Configure a clean console logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def resolve_path(rel_or_abs: str) -> Path:
    """Resolve a path relative to project root if not already absolute."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else ROOT_DIR / p


def load_config(config_path: Optional[str] = None) -> Dict:
    """Load Scraping/config.json."""
    path = Path(config_path) if config_path else Path(__file__).resolve().parent / "config.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def clean_text(text: Optional[str]) -> str:
    """Unescape HTML entities, remove stray tags/control chars, normalize spaces."""
    if not text or not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = TAG_RE.sub(" ", text)
    text = text.replace("\xa0", " ").replace("\u200b", "").replace("\r", " ").replace("\n", " ")
    text = WHITESPACE_RE.sub(" ", text)
    return text.strip()


def is_valid_url(url: str) -> bool:
    """Validate HTTP/HTTPS URL structure."""
    if not url or not isinstance(url, str):
        return False
    return bool(URL_REGEX.match(url.strip()))


def canonicalize_url(url: str) -> str:
    """Normalize URL and strip common tracking query parameters."""
    if not url or not isinstance(url, str):
        return ""
    url = url.strip()
    try:
        parsed = urllib.parse.urlparse(url)
        if not parsed.scheme or not parsed.netloc:
            return url
        qs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=False)
        filtered = [(k, v) for k, v in qs if k.lower() not in TRACKING_PARAMS]
        new_query = urllib.parse.urlencode(filtered)
        cleaned = parsed._replace(
            scheme=parsed.scheme.lower(),
            netloc=parsed.netloc.lower(),
            query=new_query,
            fragment="",
        )
        return urllib.parse.urlunparse(cleaned)
    except Exception:
        return url


def extract_domain(url: str) -> str:
    """Extract lowercase netloc from URL."""
    try:
        return urllib.parse.urlparse(url).netloc.lower()
    except Exception:
        return ""


class DomainRateLimiter:
    """Thread-safe per-domain rate limiter."""

    def __init__(self, min_interval_sec: float = 0.5):
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self._lock = threading.Lock()
        self._last_access: Dict[str, float] = {}

    def wait(self, url: str) -> None:
        if self.min_interval_sec <= 0:
            return
        domain = extract_domain(url)
        if not domain:
            return
        while True:
            with self._lock:
                now = time.monotonic()
                last = self._last_access.get(domain, 0.0)
                remaining = self.min_interval_sec - (now - last)
                if remaining <= 0:
                    self._last_access[domain] = now
                    return
            time.sleep(min(remaining, 0.25))


class RobotsCache:
    """Thread-safe robots.txt checker with graceful fallback."""

    def __init__(self, user_agent: str = "*", enabled: bool = True, timeout_sec: int = 5):
        self.user_agent = user_agent
        self.enabled = enabled
        self.timeout_sec = timeout_sec
        self._lock = threading.Lock()
        self._parsers: Dict[str, Optional[urllib.robotparser.RobotFileParser]] = {}

    def can_fetch(self, url: str) -> bool:
        if not self.enabled:
            return True
        try:
            parsed = urllib.parse.urlparse(url)
            base = f"{parsed.scheme}://{parsed.netloc}"
        except Exception:
            return True

        with self._lock:
            rp = self._parsers.get(base)
            fetched = base in self._parsers

        if not fetched:
            rp = urllib.robotparser.RobotFileParser()
            robots_url = f"{base}/robots.txt"
            rp.set_url(robots_url)
            try:
                import urllib.request
                req = urllib.request.Request(
                    robots_url,
                    headers={"User-Agent": self.user_agent},
                )
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    if resp.status >= 400:
                        rp = None
                    else:
                        raw = resp.read().decode("utf-8", errors="replace")
                        rp.parse(raw.splitlines())
            except Exception:
                rp = None
            with self._lock:
                self._parsers[base] = rp

        if rp is None:
            return True
        try:
            return rp.can_fetch(self.user_agent, url)
        except Exception:
            return True


def load_existing_origins(csv_path: Path) -> Tuple[Set[str], int]:
    """Load already-scraped Origin URLs for resume/deduplication."""
    origins: Set[str] = set()
    count = 0
    if not csv_path.exists():
        return origins, count
    with open(csv_path, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            count += 1
            origin = canonicalize_url(row.get("Origin", ""))
            if origin:
                origins.add(origin)
    return origins, count


def append_records_csv(csv_path: Path, records: Iterable[Dict[str, str]], write_header: bool) -> int:
    """Append validated article dicts to Scraper_Data/scrapped_data.csv."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if write_header else "a"
    written = 0
    with open(csv_path, mode, encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SCRAPED_COLUMNS, quoting=csv.QUOTE_MINIMAL)
        if write_header:
            writer.writeheader()
        for rec in records:
            row = {col: clean_text(str(rec.get(col, ""))) if col != "Origin" else str(rec.get(col, "")).strip() for col in SCRAPED_COLUMNS}
            writer.writerow(row)
            written += 1
    return written


def generate_scraping_summary(
    csv_path: Path,
    summary_path: Path,
    stats: Dict,
) -> Dict:
    """Scan the final scraped CSV and write Scraper_Data/summary.json."""
    total = 0
    sources: Dict[str, int] = {}
    missing_counts = {col: 0 for col in SCRAPED_COLUMNS}
    content_lengths: List[int] = []

    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                total += 1
                src = (row.get("Source") or "Unknown").strip() or "Unknown"
                sources[src] = sources.get(src, 0) + 1
                for col in SCRAPED_COLUMNS:
                    val = (row.get(col) or "").strip()
                    if not val:
                        missing_counts[col] += 1
                content_lengths.append(len((row.get("Content") or "").strip()))

    top_sources = dict(sorted(sources.items(), key=lambda x: x[1], reverse=True)[:25])
    avg_content_len = round(sum(content_lengths) / max(len(content_lengths), 1), 2)

    summary = {
        "total_articles_collected": total,
        "target_articles_limit": stats.get("target_articles", 80000),
        "unique_sources_accessed": len(sources),
        "top_sources": top_sources,
        "missing_fields": missing_counts,
        "average_content_char_length": avg_content_len,
        "scraping_statistics": {
            "rss_feeds_queried": stats.get("rss_feeds_queried", 0),
            "rss_candidates_discovered": stats.get("rss_candidates_discovered", 0),
            "requests_succeeded": stats.get("requests_succeeded", 0),
            "requests_failed": stats.get("requests_failed", 0),
            "selenium_succeeded": stats.get("selenium_succeeded", 0),
            "selenium_failed": stats.get("selenium_failed", 0),
            "robots_blocked": stats.get("robots_blocked", 0),
            "duplicates_skipped": stats.get("duplicates_skipped", 0),
            "duration_seconds": round(stats.get("duration_seconds", 0.0), 2),
            "mode": stats.get("mode", "live"),
        },
        "output_file": str(csv_path),
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
