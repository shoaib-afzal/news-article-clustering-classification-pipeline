"""
Fundus-based high-volume news article scraper.
Uses Fundus library for high-quality article extraction from multiple publishers.
Can crawl 50,000+ articles efficiently.
"""
import csv
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

try:
    from fundus import PublisherCollection, Crawler, Sitemap
    FUNDUS_AVAILABLE = True
except ImportError:
    FUNDUS_AVAILABLE = False
    print("Fundus not available. Install with: pip install fundus")


CONFIG_FILE = Path(__file__).parent / "config.json"


def load_config() -> dict:
    """Load configuration from JSON file."""
    with open(CONFIG_FILE, 'r') as f:
        return json.load(f)


CONFIG = load_config()

# Output paths
SCRAPER_DATA_DIR = Path(CONFIG.get("output_csv", "Scraper_Data/scrapped_data.csv")).parent
CSV_FILE = Path(CONFIG["output_csv"])
SUMMARY_FILE = Path(CONFIG["summary_json"])
VISUALS_DIR = Path(CONFIG.get("visuals_dir", "Scraper_Data/visuals"))

FIELDNAMES = ["title", "source", "origin", "content", "time", "author", "description"]

TARGET_ARTICLES = CONFIG.get("target_articles", 60000)
MIN_CONTENT_CHARS = CONFIG.get("min_content_chars", 100)
MAX_CONTENT_CHARS = CONFIG.get("max_content_chars", 50000)


def truncate_field(value: str, min_len: int, max_len: int) -> str:
    """Truncate or pad field to be within min/max length range."""
    if not value:
        return ""
    value = str(value).strip()
    if len(value) < min_len:
        return ""
    if len(value) > max_len:
        return value[:max_len]
    return value


def clean_text(text: str) -> str:
    """Basic text cleaning."""
    if not text:
        return ""
    import re
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


class FundusScraper:
    """High-volume news scraper using Fundus."""
    
    def __init__(self, target_articles: int = TARGET_ARTICLES):
        self.target_articles = target_articles
        self.articles_saved = 0
        self.seen_urls = set()
        self.stats = {
            "articles_collected": 0,
            "publishers_used": [],
            "start_time": time.time(),
            "errors": 0,
            "duplicates_skipped": 0,
            "non_english_skipped": 0
        }
        self.csv_file = None
        self.csv_writer = None
        
    def _init_csv(self):
        """Initialize CSV writer."""
        SCRAPER_DATA_DIR.mkdir(parents=True, exist_ok=True)
        file_exists = CSV_FILE.exists()
        self.csv_file = open(CSV_FILE, "a", newline="", encoding=CONFIG.get("encoding", "utf-8"))
        self.csv_writer = csv.DictWriter(self.csv_file, fieldnames=FIELDNAMES)
        if not file_exists:
            self.csv_writer.writeheader()
    
    def _close_csv(self):
        """Close CSV file."""
        if self.csv_file:
            self.csv_file.close()
    
    def _write_article(self, article, publisher_name: str) -> bool:
        """Write article to CSV."""
        # Filter for English language only
        if hasattr(article, 'lang') and article.lang:
            if article.lang != 'en':
                self.stats["non_english_skipped"] = self.stats.get("non_english_skipped", 0) + 1
                return False
        
        title = clean_text(article.title) if article.title else ""
        content = clean_text(article.body.text()) if article.body else ""
        
        # Get URL from meta (og:url)
        url = ""
        if hasattr(article, 'meta') and article.meta:
            url = article.meta.get('og:url', '')
        
        # Skip if no URL or duplicate
        if not url or url in self.seen_urls:
            self.stats["duplicates_skipped"] += 1
            return False
        self.seen_urls.add(url)
        
        # Get publication date
        pub_date = ""
        if hasattr(article, 'publishing_date') and article.publishing_date:
            pub_date = str(article.publishing_date)
        
        # Get author
        author = ""
        if hasattr(article, 'authors') and article.authors:
            if isinstance(article.authors, list):
                author = ", ".join(article.authors)
            else:
                author = str(article.authors)
        
        # Skip if content too short
        if len(content) < MIN_CONTENT_CHARS:
            return False
        
        row = {
            "title": truncate_field(title, 0, 500),
            "source": truncate_field(publisher_name, 0, 255),
            "origin": truncate_field(url, 0, 2048),
            "content": truncate_field(content, 150, 200),
            "time": truncate_field(pub_date, 0, 100),
            "author": truncate_field(author, 0, 255),
            "description": truncate_field(content[:200], 150, 200),
        }
        
        self.csv_writer.writerow(row)
        self.csv_file.flush()
        self.articles_saved += 1
        self.stats["articles_collected"] += 1
        
        if self.articles_saved % 100 == 0:
            print(f"[Progress] {self.articles_saved:,} / {self.target_articles:,} articles saved (duplicates skipped: {self.stats['duplicates_skipped']})")
        
        return True
    
    def crawl_publishers(self, publisher_groups: List):
        """Crawl articles from multiple publisher groups."""
        if not FUNDUS_AVAILABLE:
            print("Fundus not available")
            return
        
        self._init_csv()
        
        # Initialize crawler with all publisher groups, restricted to Sitemaps for speed
        print(f"[Init] Creating crawler with {len(publisher_groups)} publisher groups...")
        crawler = Crawler(*publisher_groups, restrict_sources_to=[Sitemap])
        
        print(f"[Start] Crawling up to {self.target_articles:,} articles...")
        start_time = time.time()
        
        try:
            # Remove max_articles limit - crawl all available articles until target reached
            print(f"[Start] Crawling until {self.target_articles:,} articles saved...")
            start_time = time.time()
            
            for article in crawler.crawl():  # No max_articles limit - crawl until exhausted or target reached
                if self.articles_saved >= self.target_articles:
                    print(f"[Target Reached] {self.target_articles:,} articles collected!")
                    break
                
                try:
                    publisher_name = getattr(article, 'publisher', 'Unknown')
                    if publisher_name not in self.stats["publishers_used"]:
                        self.stats["publishers_used"].append(publisher_name)
                    
                    success = self._write_article(article, publisher_name)
                    
                    if not success:
                        self.stats["errors"] += 1
                        
                except Exception as e:
                    self.stats["errors"] += 1
                    print(f"[Error] Processing article: {e}")
                    continue
                    
        except KeyboardInterrupt:
            print("\n[Interrupted] User stopped crawling")
        except Exception as e:
            print(f"[Error] Crawler error: {e}")
            # Continue trying to reach target if possible
        finally:
            self._close_csv()
        
        elapsed = time.time() - start_time
        print(f"\n[Complete] Saved {self.articles_saved:,} articles in {elapsed:.1f}s")
        print(f"[Rate] {self.articles_saved/elapsed:.1f} articles/sec")
        print(f"[Publishers] {len(self.stats['publishers_used'])}: {', '.join(self.stats['publishers_used'][:10])}...")
        
        self._save_summary(elapsed)
    
    def _save_summary(self, elapsed: float):
        """Save scraping summary."""
        VISUALS_DIR.mkdir(parents=True, exist_ok=True)
        summary = {
            "timestamp": datetime.now().isoformat(),
            "target_articles": self.target_articles,
            "articles_collected": self.articles_saved,
            "articles_per_second": self.articles_saved / elapsed if elapsed > 0 else 0,
            "total_time_seconds": elapsed,
            "publishers_used": self.stats["publishers_used"],
            "publisher_count": len(self.stats["publishers_used"]),
            "errors": self.stats["errors"],
            "duplicates_skipped": self.stats["duplicates_skipped"],
            "non_english_skipped": self.stats["non_english_skipped"],
            "output_file": str(CSV_FILE),
            "method": "Fundus (Sitemap-based crawling)"
        }
        
        with open(SUMMARY_FILE, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"[Summary] Saved to {SUMMARY_FILE}")


def get_publisher_groups(config: dict) -> List:
    """Get publisher groups from config."""
    publisher_names = config.get("publisher_collections", ["us", "uk"])
    groups = []
    for name in publisher_names:
        if hasattr(PublisherCollection, name):
            groups.append(getattr(PublisherCollection, name))
        else:
            print(f"[Warning] Publisher collection '{name}' not found in Fundus")
    return groups


def main():
    """Main entry point."""
    if not FUNDUS_AVAILABLE:
        print("Fundus not installed. Run: pip install fundus")
        return
    
    print("=" * 60)
    print("FUNDUS HIGH-VOLUME NEWS SCRAPER")
    print(f"Target: {TARGET_ARTICLES:,} articles")
    print("=" * 60)
    
    publisher_groups = get_publisher_groups(CONFIG)
    print(f"[Config] Using {len(publisher_groups)} publisher collections: {[g.__name__ for g in publisher_groups]}")
    
    scraper = FundusScraper(target_articles=TARGET_ARTICLES)
    scraper.crawl_publishers(publisher_groups)
    
    print("\nDone!")


if __name__ == "__main__":
    main()