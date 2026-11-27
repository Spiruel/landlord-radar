# main.py
from scraper import OpenRentScraper
from parser import PropertyParser
from storage import init_db, save_property
from config import (
    OUTPUT_DB, BASE_URL, MAX_PAGES, REQUEST_DELAY, DEFAULT_PARAMS,
    PRIORITY_LOCATIONS, SECONDARY_LOCATIONS, SCRAPE_SECONDARY,
)
import time

def is_likely_hmo(url: str) -> bool:
    """Heuristic to determine if a listing is worth scraping based on its URL slug."""
    url_lower = url.lower()
    # Always scrape rooms, bedsits, and explicitly shared properties
    if any(kw in url_lower for kw in ["room", "share", "bedsit", "hmo", "studio"]):
        return True
    # 1 and 2 bed properties are almost never HMOs (statutorily requires 3+ occupants from 2+ households)
    if "1-bed" in url_lower or "2-bed" in url_lower:
        return False
    # 3+ bed properties might be HMOs rented as a whole to sharers
    return True

def _priority_score(url: str) -> int:
    """Sort key so room-shares and explicit HMOs get processed before
    plain 3+ bed whole-property listings within one location's results."""
    url_lower = url.lower()
    if any(kw in url_lower for kw in ["room", "share", "bedsit", "hmo"]):
        return 0  # Highest priority
    return 1      # Normal priority (e.g. 3+ bed houses)


def scrape_location(location: str, parser: PropertyParser, counters: dict) -> None:
    """Scrape one location term, updating counters['saved']/['skipped'] in
    place - shared by both the priority and secondary phases in main()."""
    print(f"\n--- Scraping location: {location} ---")
    params = DEFAULT_PARAMS.copy()
    params["term"] = location

    scraper = OpenRentScraper(params=params)
    try:
        listing_links = scraper.scrape_all(max_pages=MAX_PAGES)
    except Exception as e:
        print(f"Failed to scrape search pages for '{location}' after retries: {e}")
        return

    if not listing_links:
        print(f"No listings found for {location}.")
        return

    listing_links.sort(key=_priority_score)

    for i, link in enumerate(listing_links, 1):
        if not is_likely_hmo(link):
            print(f"Skipping {location} {i}/{len(listing_links)} (unlikely HMO): {link}")
            counters["skipped"] += 1
            continue

        print(f"Processing {location} {i}/{len(listing_links)}: {link}")
        try:
            html = parser.fetch_property_page(link)
            data = parser.parse_property(link, html)
            save_property(OUTPUT_DB, data)
            counters["saved"] += 1
        except Exception as e:
            print(f"Error processing {link}: {e}")
        time.sleep(REQUEST_DELAY)  # be respectful


def main():
    print("Starting OpenRent HMO scraper...")
    parser = PropertyParser(BASE_URL)

    # Initialize DB (creates table if not exists)
    conn = init_db(OUTPUT_DB)
    conn.close()

    counters = {"saved": 0, "skipped": 0}

    print(f"\n=== Priority (ground-truth-covered) locations: {len(PRIORITY_LOCATIONS)} ===")
    for location in PRIORITY_LOCATIONS:
        scrape_location(location, parser, counters)

    if SCRAPE_SECONDARY:
        print(f"\n=== Priority locations done. Moving to {len(SECONDARY_LOCATIONS)} secondary location(s) ===")
        for location in SECONDARY_LOCATIONS:
            scrape_location(location, parser, counters)
    else:
        print("\nSCRAPE_SECONDARY is False - stopping after priority locations.")

    print("\nScraping completed.")
    print(f"Total properties processed and saved to {OUTPUT_DB}: {counters['saved']}")
    print(f"Total properties skipped (unlikely HMOs): {counters['skipped']}")

if __name__ == "__main__":
    main()
