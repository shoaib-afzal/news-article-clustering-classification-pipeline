"""
Scraping/feeds.py
=================
RSS / Atom feed discovery and metadata extraction.
Collects candidate article entries across global publishers and topical feeds,
yielding standardized metadata ready for full-content scraping.
"""

import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Set
import random
import requests

try:
    import feedparser
except ImportError:
    feedparser = None

from utils import (
    canonicalize_url,
    clean_text,
    extract_domain,
    is_valid_url,
    setup_logger,
)

logger = setup_logger("scraping.feeds")


def build_feed_catalog(config: Dict) -> List[Dict[str, str]]:
    """Build complete list of static RSS feeds plus optional regional/topic Google News RSS feeds."""
    feeds = list(config.get("rss_feeds", []))

    if config.get("expand_topic_queries", True):
        topics = config.get("google_news_topics", [])
        regions = config.get("google_news_regions", [{"gl": "US", "hl": "en-US", "ceid": "US:en"}])
        for reg in regions:
            gl = reg.get("gl", "US")
            hl = reg.get("hl", "en-US")
            ceid = reg.get("ceid", "US:en")
            for topic in topics:
                q = urllib.parse.quote_plus(topic)
                feeds.append({
                    "name": f"GoogleNews-{gl}-{topic}",
                    "url": f"https://news.google.com/rss/search?q={q}&hl={hl}&gl={gl}&ceid={ceid}",
                })
    return feeds


def _parse_xml_fallback(raw_xml: bytes, feed_name: str) -> List[Dict[str, str]]:
    """Stdlib XML RSS/Atom parser fallback when feedparser is unavailable."""
    entries: List[Dict[str, str]] = []
    try:
        root = ET.fromstring(raw_xml)
    except ET.ParseError:
        return entries

    # RSS 2.0 <item> or Atom <entry>
    items = root.findall(".//item")
    if not items:
        items = root.findall(".//{http://www.w3.org/2005/Atom}entry")

    for item in items:
        def _find_text(tags: List[str]) -> str:
            for t in tags:
                el = item.find(t)
                if el is not None and el.text:
                    return el.text
            return ""

        title = clean_text(_find_text(["title", "{http://www.w3.org/2005/Atom}title"]))
        link = _find_text(["link", "{http://www.w3.org/2005/Atom}link"])
        if not link:
            link_el = item.find("{http://www.w3.org/2005/Atom}link")
            if link_el is not None:
                link = link_el.attrib.get("href", "")
        link = canonicalize_url(link)
        if not title or not is_valid_url(link):
            continue

        pub_time = clean_text(_find_text([
            "pubDate", "published", "updated",
            "{http://www.w3.org/2005/Atom}published",
            "{http://www.w3.org/2005/Atom}updated",
            "{http://purl.org/dc/elements/1.1/}date",
        ]))
        author = clean_text(_find_text([
            "author", "{http://purl.org/dc/elements/1.1/}creator",
            "{http://www.w3.org/2005/Atom}author/{http://www.w3.org/2005/Atom}name",
        ]))
        desc = clean_text(_find_text([
            "description", "summary",
            "{http://www.w3.org/2005/Atom}summary",
            "{http://www.w3.org/2005/Atom}content",
        ]))
        source_el = item.find("source")
        source = clean_text(source_el.text) if source_el is not None and source_el.text else feed_name

        entries.append({
            "Title": title,
            "Source": source or extract_domain(link),
            "Origin": link,
            "Content": "",
            "Time": pub_time,
            "Author": author,
            "Description": desc,
        })
    return entries


def fetch_single_feed(
    feed_info: Dict[str, str],
    timeout_sec: int = 15,
    user_agents: Optional[List[str]] = None,
) -> List[Dict[str, str]]:
    """Fetch and parse a single RSS/Atom feed into normalized candidate records."""
    url = feed_info.get("url", "")
    feed_name = feed_info.get("name", "") or extract_domain(url)
    ua = random.choice(user_agents) if user_agents else "Mozilla/5.0 (compatible; NewsResearchBot/1.0)"
    headers = {"User-Agent": ua, "Accept": "application/rss+xml, application/xml, text/xml, */*"}

    try:
        resp = requests.get(url, headers=headers, timeout=timeout_sec)
        if resp.status_code >= 400 or not resp.content:
            return []
    except Exception:
        return []

    if feedparser is None:
        return _parse_xml_fallback(resp.content, feed_name)

    parsed = feedparser.parse(resp.content)
    feed_title = clean_text(getattr(parsed.feed, "title", "")) or feed_name
    results: List[Dict[str, str]] = []

    for entry in getattr(parsed, "entries", []):
        title = clean_text(entry.get("title", ""))
        link = canonicalize_url(entry.get("link", ""))
        if not title or not is_valid_url(link):
            continue

        # Handle source attribution (Google News entries include entry.source.title)
        source = ""
        src_obj = entry.get("source")
        if isinstance(src_obj, dict):
            source = clean_text(src_obj.get("title", ""))
        elif hasattr(src_obj, "title"):
            source = clean_text(getattr(src_obj, "title", ""))
        if not source:
            source = feed_title

        pub_time = clean_text(
            entry.get("published") or entry.get("updated") or entry.get("pubDate") or ""
        )
        author = clean_text(entry.get("author", ""))
        desc = clean_text(entry.get("summary") or entry.get("description") or "")

        # Extract full RSS content:encoded if provided by feed
        inline_content = ""
        content_list = entry.get("content")
        if isinstance(content_list, list) and content_list:
            inline_content = clean_text(content_list[0].get("value", ""))

        # Google News RSS often appends " - Publisher" to title; strip redundant suffix
        if source and title.endswith(f" - {source}"):
            title = title[: -len(f" - {source}")].strip()

        results.append({
            "Title": title,
            "Source": source or extract_domain(link),
            "Origin": link,
            "Content": inline_content,
            "Time": pub_time,
            "Author": author,
            "Description": desc,
        })
    return results


def collect_feed_candidates(
    config: Dict,
    existing_origins: Optional[Set[str]] = None,
    max_candidates: Optional[int] = None,
) -> Dict:
    """Concurrently harvest RSS candidates from all configured feeds."""
    catalog = build_feed_catalog(config)
    seen: Set[str] = set(existing_origins or set())
    candidates: List[Dict[str, str]] = []
    duplicates_skipped = 0
    timeout_sec = int(config.get("request_timeout_sec", 15))
    user_agents = config.get("user_agents", [])
    workers = min(int(config.get("max_workers", 16)), max(len(catalog), 1))

    logger.info(f"Querying {len(catalog)} RSS/Atom feeds with {workers} workers...")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(fetch_single_feed, feed, timeout_sec, user_agents): feed
            for feed in catalog
        }
        for future in as_completed(future_map):
            try:
                items = future.result()
            except Exception:
                items = []
            for item in items:
                origin = item["Origin"]
                if origin in seen:
                    duplicates_skipped += 1
                    continue
                seen.add(origin)
                candidates.append(item)
                if max_candidates and len(candidates) >= max_candidates:
                    break
            if max_candidates and len(candidates) >= max_candidates:
                break

    logger.info(
        f"Discovered {len(candidates)} unique article URLs "
        f"(skipped {duplicates_skipped} duplicates)."
    )
    return {
        "candidates": candidates,
        "feeds_queried": len(catalog),
        "duplicates_skipped": duplicates_skipped,
    }
