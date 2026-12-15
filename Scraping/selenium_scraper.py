"""
Scraping/selenium_scraper.py
============================
Browser-automation-based scraper using Selenium WebDriver (headless Chrome/Firefox)
for JavaScript-rendered news sites where static HTTP requests fail or return shells.
"""

from typing import Dict, List, Optional, Tuple
from request_scraper import extract_article_from_html
from utils import DomainRateLimiter, RobotsCache, canonicalize_url, setup_logger

logger = setup_logger("scraping.selenium")

try:
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options as ChromeOptions
    from selenium.webdriver.firefox.options import Options as FirefoxOptions
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC
    SELENIUM_AVAILABLE = True
except ImportError:
    SELENIUM_AVAILABLE = False


class SeleniumArticleScraper:
    """Reusable headless browser wrapper with graceful driver detection."""

    def __init__(self, headless: bool = True, timeout_sec: int = 20):
        self.headless = headless
        self.timeout_sec = timeout_sec
        self.driver = None
        self.available = False
        if SELENIUM_AVAILABLE:
            self._init_driver()

    def _init_driver(self) -> None:
        try:
            options = ChromeOptions()
            if self.headless:
                options.add_argument("--headless=new")
            options.add_argument("--no-sandbox")
            options.add_argument("--disable-dev-shm-usage")
            options.add_argument("--disable-gpu")
            options.add_argument("--window-size=1920,1080")
            options.add_argument("--disable-blink-features=AutomationControlled")
            self.driver = webdriver.Chrome(options=options)
            self.driver.set_page_load_timeout(self.timeout_sec)
            self.available = True
            return
        except Exception:
            pass

        try:
            ff_options = FirefoxOptions()
            if self.headless:
                ff_options.add_argument("--headless")
            self.driver = webdriver.Firefox(options=ff_options)
            self.driver.set_page_load_timeout(self.timeout_sec)
            self.available = True
            return
        except Exception as exc:
            logger.warning(f"Selenium browser driver unavailable ({exc}). Skipping JS fallback.")
            self.driver = None
            self.available = False

    def scrape(
        self,
        candidate: Dict[str, str],
        rate_limiter: DomainRateLimiter,
        robots_cache: RobotsCache,
    ) -> Tuple[Dict[str, str], bool]:
        """Render URL in headless browser and extract full article fields."""
        if not self.available or self.driver is None:
            return candidate, False

        url = candidate["Origin"]
        if not robots_cache.can_fetch(url):
            return candidate, False

        rate_limiter.wait(url)
        try:
            self.driver.get(url)
            WebDriverWait(self.driver, min(self.timeout_sec, 10)).until(
                EC.presence_of_element_located((By.TAG_NAME, "body"))
            )
            html_text = self.driver.page_source
            final_url = canonicalize_url(self.driver.current_url) or url
            parsed, _ = extract_article_from_html(html_text, final_url)

            merged = dict(candidate)
            merged["Origin"] = final_url
            for field in ("Title", "Source", "Content", "Time", "Author", "Description"):
                if parsed.get(field) and (not merged.get(field) or field == "Content"):
                    if field == "Content":
                        if len(parsed["Content"]) > len(merged.get("Content", "")):
                            merged["Content"] = parsed["Content"]
                    else:
                        merged[field] = parsed[field]
            return merged, len(merged.get("Content", "")) >= 100
        except Exception:
            return candidate, False

    def close(self) -> None:
        if self.driver is not None:
            try:
                self.driver.quit()
            except Exception:
                pass
            self.driver = None
            self.available = False
