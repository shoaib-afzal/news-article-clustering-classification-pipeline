"""
Scraping/request_scraper.py
===========================
HTTP request-based article extractor with retry logic, per-domain rate limiting,
robots.txt checks, JSON-LD / OpenGraph metadata extraction, and clean HTML body parsing.
"""

import json
import random
import re
from typing import Dict, List, Optional, Tuple
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None

try:
    import trafilatura
except ImportError:
    trafilatura = None

from utils import (
    DomainRateLimiter,
    RobotsCache,
    canonicalize_url,
    clean_text,
    extract_domain,
    setup_logger,
)

logger = setup_logger("scraping.requests")

JS_CHALLENGE_MARKERS = (
    "enable javascript",
    "please enable js",
    "requires javascript",
    "checking your browser",
    "javascript is disabled",
)


def build_session(max_retries: int = 3) -> requests.Session:
    """Create a pooled requests Session with exponential backoff on transient failures."""
    session = requests.Session()
    retry = Retry(
        total=max_retries,
        backoff_factor=0.6,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "HEAD"],
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=32, pool_maxsize=32)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


def _extract_json_ld(soup) -> Dict[str, str]:
    """Extract structured article metadata from JSON-LD script tags."""
    meta: Dict[str, str] = {}
    if soup is None:
        return meta
    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw = script.string or script.get_text()
        if not raw:
            continue
        try:
            data = json.loads(raw)
        except Exception:
            continue
        items = data if isinstance(data, list) else [data]
        for obj in items:
            if not isinstance(obj, dict):
                continue
            if "@graph" in obj and isinstance(obj["@graph"], list):
                items.extend(obj["@graph"])
                continue
            obj_type = str(obj.get("@type", "")).lower()
            if any(t in obj_type for t in ("article", "newsarticle", "reportage", "blogposting")):
                if not meta.get("Title") and obj.get("headline"):
                    meta["Title"] = clean_text(str(obj["headline"]))
                if not meta.get("Description") and obj.get("description"):
                    meta["Description"] = clean_text(str(obj["description"]))
                if not meta.get("Time") and obj.get("datePublished"):
                    meta["Time"] = clean_text(str(obj["datePublished"]))
                if not meta.get("Content") and obj.get("articleBody"):
                    meta["Content"] = clean_text(str(obj["articleBody"]))
                author = obj.get("author")
                if not meta.get("Author") and author:
                    if isinstance(author, dict):
                        meta["Author"] = clean_text(str(author.get("name", "")))
                    elif isinstance(author, list) and author:
                        names = [
                            clean_text(a.get("name", "")) if isinstance(a, dict) else clean_text(str(a))
                            for a in author
                        ]
                        meta["Author"] = ", ".join(n for n in names if n)
                    elif isinstance(author, str):
                        meta["Author"] = clean_text(author)
    return meta


def extract_article_from_html(html_text: str, url: str = "") -> Tuple[Dict[str, str], bool]:
    """
    Parse raw HTML into {Title, Source, Origin, Content, Time, Author, Description}.
    Returns (extracted_fields, needs_selenium_flag).
    """
    extracted = {
        "Title": "",
        "Source": "",
        "Origin": url,
        "Content": "",
        "Time": "",
        "Author": "",
        "Description": "",
    }
    if not html_text:
        return extracted, True

    lower_html = html_text.lower()
    needs_selenium = len(html_text) < 1500 and any(m in lower_html for m in JS_CHALLENGE_MARKERS)

    # Try trafilatura first for clean main-body extraction
    if trafilatura is not None:
        try:
            body = trafilatura.extract(
                html_text,
                include_comments=False,
                include_tables=False,
                no_fallback=False,
            )
            if body:
                extracted["Content"] = clean_text(body)
        except Exception:
            pass

    if BeautifulSoup is None:
        if not extracted["Content"]:
            paragraphs = re.findall(r"<p[^>]*>(.*?)</p>", html_text, flags=re.IGNORECASE | re.DOTALL)
            extracted["Content"] = clean_text(" ".join(paragraphs))
        return extracted, needs_selenium or len(extracted["Content"]) < 100

    soup = BeautifulSoup(html_text, "html.parser")
    ld_meta = _extract_json_ld(soup)
    for k, v in ld_meta.items():
        if v and not extracted.get(k):
            extracted[k] = v

    def _meta(attr_name: str, attr_val: str) -> str:
        tag = soup.find("meta", attrs={attr_name: attr_val})
        return clean_text(tag.get("content", "")) if tag and tag.get("content") else ""

    if not extracted["Title"]:
        extracted["Title"] = _meta("property", "og:title") or _meta("name", "twitter:title")
        if not extracted["Title"] and soup.title and soup.title.string:
            extracted["Title"] = clean_text(soup.title.string)

    if not extracted["Source"]:
        extracted["Source"] = _meta("property", "og:site_name") or extract_domain(url)

    if not extracted["Description"]:
        extracted["Description"] = (
            _meta("property", "og:description")
            or _meta("name", "description")
            or _meta("name", "twitter:description")
        )

    if not extracted["Author"]:
        extracted["Author"] = (
            _meta("name", "author")
            or _meta("property", "article:author")
            or _meta("name", "byl")
        )

    if not extracted["Time"]:
        extracted["Time"] = (
            _meta("property", "article:published_time")
            or _meta("name", "pubdate")
            or _meta("name", "publishdate")
        )
        if not extracted["Time"]:
            time_tag = soup.find("time")
            if time_tag:
                extracted["Time"] = clean_text(time_tag.get("datetime") or time_tag.get_text())

    if len(extracted["Content"]) < 120:
        for noisy in soup(["script", "style", "noscript", "nav", "header", "footer", "aside", "form", "iframe"]):
            noisy.decompose()

        container = (
            soup.find("article")
            or soup.find(attrs={"role": "main"})
            or soup.find("main")
            or soup.body
            or soup
        )
        paragraphs = [
            clean_text(p.get_text(" ", strip=True))
            for p in container.find_all("p")
        ]
        good_paragraphs = [p for p in paragraphs if len(p) >= 35]
        if good_paragraphs:
            extracted["Content"] = clean_text(" ".join(good_paragraphs))

    if len(extracted["Content"]) < 120 and any(m in lower_html for m in JS_CHALLENGE_MARKERS):
        needs_selenium = True

    return extracted, needs_selenium


def scrape_article_requests(
    candidate: Dict[str, str],
    session: requests.Session,
    rate_limiter: DomainRateLimiter,
    robots_cache: RobotsCache,
    timeout_sec: int = 15,
    user_agents: Optional[List[str]] = None,
) -> Tuple[Dict[str, str], str]:
    """
    Fetch full article details via HTTP requests.
    Returns (merged_record, status) where status in {'ok', 'needs_selenium', 'robots_blocked', 'failed'}.
    """
    url = candidate["Origin"]
    if not robots_cache.can_fetch(url):
        return candidate, "robots_blocked"

    rate_limiter.wait(url)
    ua = random.choice(user_agents) if user_agents else "Mozilla/5.0 (compatible; NewsResearchBot/1.0)"
    headers = {
        "User-Agent": ua,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }

    try:
        resp = session.get(url, headers=headers, timeout=timeout_sec, allow_redirects=True)
        if resp.status_code >= 400:
            status = "needs_selenium" if resp.status_code in (403, 406, 418) else "failed"
            return candidate, status
        final_url = canonicalize_url(resp.url) or url
        parsed, needs_selenium = extract_article_from_html(resp.text, final_url)
    except Exception:
        return candidate, "failed"

    merged = dict(candidate)
    merged["Origin"] = final_url
    for field in ("Title", "Source", "Content", "Time", "Author", "Description"):
        if parsed.get(field) and (not merged.get(field) or field == "Content"):
            if field == "Content":
                if len(parsed["Content"]) > len(merged.get("Content", "")):
                    merged["Content"] = parsed["Content"]
            else:
                merged[field] = parsed[field]

    if len(merged.get("Content", "")) < 120 and needs_selenium:
        return merged, "needs_selenium"
    return merged, "ok"
