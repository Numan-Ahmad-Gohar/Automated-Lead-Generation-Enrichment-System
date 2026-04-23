"""
src/scraper.py
==============
Robust, anti-detection Selenium scraper for extracting business leads.

Target source: Google Maps "business directory" search results.
Extracted fields per lead:
    - company_name  : str
    - website       : str
    - industry      : str
    - about_text    : str   (used downstream by the AI engine)

Anti-bot techniques employed:
    1. undetected-chromedriver     — patches Selenium's CDP fingerprint
    2. Randomised User-Agent       — via fake-useragent
    3. Random human-like delays    — between every action and page load
    4. Randomised window size      — avoids headless viewport fingerprint
    5. Disabled automation flags   — via ChromeOptions arguments
    6. Simulated human scroll      — scroll before extracting content
    7. Tenacity retry decorator    — retries transient network errors
"""

import logging
import os
import random
import time
from dataclasses import dataclass, field
from typing import Optional

import undetected_chromedriver as uc
from dotenv import load_dotenv
from fake_useragent import UserAgent
from selenium.common.exceptions import (
    NoSuchElementException,
    TimeoutException,
    WebDriverException,
)
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

load_dotenv()

log = logging.getLogger("lead_gen.scraper")

# ---------------------------------------------------------------------------
# Configuration — sourced from .env with sensible fallbacks
# ---------------------------------------------------------------------------
HEADLESS: bool = os.getenv("HEADLESS", "true").lower() == "true"
DELAY_MIN: float = float(os.getenv("SCRAPE_DELAY_MIN", "2"))
DELAY_MAX: float = float(os.getenv("SCRAPE_DELAY_MAX", "6"))
MAX_LEADS: int = int(os.getenv("MAX_LEADS", "50"))

# Common desktop resolutions to blend in
_WINDOW_SIZES: list[tuple[int, int]] = [
    (1366, 768),
    (1440, 900),
    (1536, 864),
    (1600, 900),
    (1920, 1080),
]


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
@dataclass
class Lead:
    """Represents a single scraped business lead."""

    company_name: str = ""
    website: str = ""
    industry: str = ""
    about_text: str = ""
    source_url: str = ""


# ---------------------------------------------------------------------------
# Driver factory
# ---------------------------------------------------------------------------
def build_driver() -> uc.Chrome:
    """
    Construct and return a stealth-patched Chrome WebDriver instance.

    Uses ``undetected_chromedriver`` to bypass common bot-detection
    fingerprinting checks (navigator.webdriver, CDP signals, etc.).

    Returns
    -------
    uc.Chrome
        A configured, ready-to-use Chrome driver.
    """
    ua = UserAgent()
    options = uc.ChromeOptions()

    # --- Stealth flags ---
    options.add_argument(f"--user-agent={ua.random}")
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-gpu")
    options.add_argument("--lang=en-US,en;q=0.9")

    # Randomise window size so the viewport doesn't scream "headless bot"
    width, height = random.choice(_WINDOW_SIZES)
    options.add_argument(f"--window-size={width},{height}")

    if HEADLESS:
        # undetected_chromedriver uses its own headless flag
        options.add_argument("--headless=new")

    driver = uc.Chrome(options=options)

    # Mask navigator.webdriver via JS injection before any page load
    driver.execute_cdp_cmd(
        "Page.addScriptToEvaluateOnNewDocument",
        {
            "source": """
                Object.defineProperty(navigator, 'webdriver', {
                    get: () => undefined
                });
                window.chrome = { runtime: {} };
                Object.defineProperty(navigator, 'plugins', {
                    get: () => [1, 2, 3, 4, 5],
                });
                Object.defineProperty(navigator, 'languages', {
                    get: () => ['en-US', 'en'],
                });
            """
        },
    )

    log.info("Chrome driver initialised (headless=%s, window=%dx%d)", HEADLESS, width, height)
    return driver


# ---------------------------------------------------------------------------
# Human-behaviour helpers
# ---------------------------------------------------------------------------
def _random_delay(min_s: float = DELAY_MIN, max_s: float = DELAY_MAX) -> None:
    """
    Sleep for a random duration to mimic human browsing cadence.

    Parameters
    ----------
    min_s : float
        Minimum sleep time in seconds.
    max_s : float
        Maximum sleep time in seconds.
    """
    delay = random.uniform(min_s, max_s)
    log.debug("Sleeping %.2fs ...", delay)
    time.sleep(delay)


def _human_scroll(driver: uc.Chrome, pause: float = 0.8) -> None:
    """
    Scroll the page gradually to simulate a human reading the content.

    Parameters
    ----------
    driver : uc.Chrome
        Active WebDriver session.
    pause : float
        Pause time in seconds between each scroll step.
    """
    scroll_height: int = driver.execute_script("return document.body.scrollHeight")
    current_pos: int = 0
    step: int = random.randint(200, 400)

    while current_pos < scroll_height:
        current_pos = min(current_pos + step, scroll_height)
        driver.execute_script(f"window.scrollTo(0, {current_pos});")
        time.sleep(pause + random.uniform(0, 0.4))

    # Scroll back to the top naturally
    driver.execute_script("window.scrollTo(0, 0);")


def _safe_find_text(driver: uc.Chrome, by: By, selector: str, default: str = "") -> str:
    """
    Attempt to find an element and return its stripped text.

    Returns ``default`` instead of raising if the element is absent.

    Parameters
    ----------
    driver : uc.Chrome
        Active WebDriver session.
    by : By
        Selenium locator strategy (e.g. ``By.CSS_SELECTOR``).
    selector : str
        The selector string.
    default : str
        Value returned when the element cannot be found.

    Returns
    -------
    str
        The element's text content or ``default``.
    """
    try:
        el = driver.find_element(by, selector)
        return el.text.strip()
    except NoSuchElementException:
        return default


# ---------------------------------------------------------------------------
# Core scraping logic
# ---------------------------------------------------------------------------
@retry(
    retry=retry_if_exception_type((TimeoutException, WebDriverException)),
    wait=wait_exponential(multiplier=1, min=4, max=30),
    stop=stop_after_attempt(3),
    reraise=True,
)
def _scrape_google_maps_results(
    driver: uc.Chrome,
    query: str,
    max_results: int,
) -> list[Lead]:
    """
    Scrape business listings from Google Maps for a given search query.

    This function performs a headless Google Maps search, scrolls through
    the results panel, and extracts company name, website, and category
    (industry) for each listing.

    Parameters
    ----------
    driver : uc.Chrome
        An active, stealth-configured Chrome driver.
    query : str
        Search term, e.g. "digital marketing agencies in New York".
    max_results : int
        Stop collecting after this many leads.

    Returns
    -------
    list[Lead]
        A list of partially populated Lead dataclass instances.
        ``about_text`` is populated in a separate detail-page pass.

    Raises
    ------
    TimeoutException
        If the results panel does not appear within 20 seconds.
    WebDriverException
        On unrecoverable driver errors (auto-retried by tenacity).
    """
    search_url = f"https://www.google.com/maps/search/{query.replace(' ', '+')}"
    log.info("Navigating to: %s", search_url)
    driver.get(search_url)
    _random_delay(3, 5)

    # Wait for the results sidebar to load
    try:
        WebDriverWait(driver, 20).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, "div[role='feed']"))
        )
    except TimeoutException:
        log.error("Results feed did not load. The page structure may have changed.")
        raise

    leads: list[Lead] = []
    seen_names: set[str] = set()
    scroll_attempts = 0
    max_scroll_attempts = 20

    results_panel = driver.find_element(By.CSS_SELECTOR, "div[role='feed']")

    while len(leads) < max_results and scroll_attempts < max_scroll_attempts:
        # Collect all currently visible result cards
        cards = driver.find_elements(By.CSS_SELECTOR, "div[role='feed'] > div > div > a")

        for card in cards:
            if len(leads) >= max_results:
                break
            try:
                name = card.get_attribute("aria-label") or ""
                name = name.strip()
                href = card.get_attribute("href") or ""

                if not name or name in seen_names:
                    continue

                seen_names.add(name)

                # Click the card to open the detail panel
                driver.execute_script("arguments[0].click();", card)
                _random_delay(2, 4)

                lead = _extract_detail_panel(driver, name, href)
                leads.append(lead)
                log.info("[%d/%d] Scraped: %s", len(leads), max_results, lead.company_name)

                # Return focus to the results list
                driver.find_element(By.CSS_SELECTOR, "button[aria-label='Back']").click()
                _random_delay(1.5, 3)

            except (NoSuchElementException, WebDriverException) as exc:
                log.warning("Skipping card due to error: %s", exc)
                continue

        # Scroll the results panel to load more listings
        driver.execute_script("arguments[0].scrollTop += 800;", results_panel)
        _random_delay(1.5, 3)
        scroll_attempts += 1

    log.info("Finished scraping. Total leads collected: %d", len(leads))
    return leads


def _extract_detail_panel(driver: uc.Chrome, name: str, source_href: str) -> Lead:
    """
    Extract structured data from an open Google Maps detail panel.

    Parameters
    ----------
    driver : uc.Chrome
        Active WebDriver session with the detail panel open.
    name : str
        Pre-extracted company name from the search result card.
    source_href : str
        The Google Maps URL of this business listing.

    Returns
    -------
    Lead
        A populated Lead instance.
    """
    _human_scroll(driver, pause=0.5)

    # Website
    website = ""
    try:
        website_el = driver.find_element(
            By.CSS_SELECTOR, "a[data-item-id='authority']"
        )
        website = website_el.get_attribute("href") or ""
    except NoSuchElementException:
        pass

    # Industry / category
    industry = _safe_find_text(
        driver,
        By.CSS_SELECTOR,
        "button[jsaction*='category']",
        default="Unknown",
    )

    # About / description text — shown under "Overview" tab
    about_text = _safe_find_text(
        driver,
        By.CSS_SELECTOR,
        "div[data-attrid='kc:/local:description'] span",
        default="",
    )
    if not about_text:
        # Fallback: grab the editorial summary block
        about_text = _safe_find_text(
            driver,
            By.XPATH,
            "//div[contains(@class,'fontBodyMedium') and string-length(text())>30][1]",
            default="",
        )

    return Lead(
        company_name=name,
        website=website,
        industry=industry,
        about_text=about_text,
        source_url=source_href,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def run_scraper(query: str, max_leads: int = MAX_LEADS) -> list[Lead]:
    """
    Entry point for the scraping pipeline.

    Builds a stealth Chrome driver, performs the scrape, and tears the
    driver down gracefully — even on failure.

    Parameters
    ----------
    query : str
        Natural-language search query describing the target businesses.
        Example: ``"SaaS startups in Austin Texas"``
    max_leads : int
        Maximum number of leads to collect. Defaults to ``MAX_LEADS``
        from the ``.env`` file.

    Returns
    -------
    list[Lead]
        Raw lead data ready for enrichment and deduplication.

    Example
    -------
    >>> from src.scraper import run_scraper
    >>> leads = run_scraper("digital marketing agencies in Chicago", max_leads=20)
    >>> print(leads[0])
    """
    log.info("Starting scraper | query='%s' | max_leads=%d", query, max_leads)
    driver: Optional[uc.Chrome] = None

    try:
        driver = build_driver()
        leads = _scrape_google_maps_results(driver, query, max_leads)
        return leads

    except Exception as exc:
        log.exception("Scraper encountered a fatal error: %s", exc)
        return []

    finally:
        if driver:
            driver.quit()
            log.info("Browser session closed.")
