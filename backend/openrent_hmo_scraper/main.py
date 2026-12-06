# main.py
import argparse
import datetime as dt
import glob
import hashlib
import json
import re
import signal
import time
from pathlib import Path

import requests

from config import (
    BASE_URL,
    REFETCH_DAYS,
    BATCH_SIZE,
    DEFAULT_PARAMS,
    DELTA_DIR,
    HEARTBEAT_FILE,
    INCREMENTAL_MAX_PAGES,
    MAX_PAGES,
    OUTPUT_DB,
    REFRESH_DAYS,
    REQUEST_DELAY,
    SCRAPE_SECONDARY,
    STOP_AFTER_KNOWN_PAGES,
    TARGETS_FILE,
    TOUCH_MIN_AGE_HOURS,
    USER_AGENT,
    load_target_locations,
)
from parser import PropertyParser
from scraper import AdaptivePacer, ListingGoneError, OpenRentScraper, listing_id_from_url
from storage import PropertyStore, merge_delta_parquets


_TIER_RANK = {
    "high_confidence": 0,
    "active_indexed": 0,
    "partial_indexed": 1,
    "stale_indexed": 2,
    "secondary": 3,
}

_MANDATORY_HMO_BEDS_RE = re.compile(r"(?:^|[-/])([5-9]|1[0-9])-bed\b")


def is_likely_hmo(url: str) -> bool:
    """Heuristic to determine if a listing is worth scraping based on its URL slug."""
    url_lower = url.lower()
    # Always scrape rooms, bedsits, and explicitly shared properties
    if any(kw in url_lower for kw in ["room", "share", "bedsit", "hmo"]):
        return True
    # 1 and 2 bed properties (and studios) are almost never HMOs (3+ occupants, 2+ households)
    if "1-bed" in url_lower or "2-bed" in url_lower or "studio" in url_lower:
        return False
    # 3+ bed properties might be HMOs rented as a whole to sharers
    return True


def _priority_score(url: str) -> int:
    """3-tier priority key: rooms/shares/HMO (0) -> 5+ bed mandatory-HMO houses (1) -> 3-4 bed (2)."""
    url_lower = url.lower()
    if any(kw in url_lower for kw in ["room", "share", "bedsit", "hmo"]):
        return 0  # Highest priority: explicit room/share/HMO adverts
    if _MANDATORY_HMO_BEDS_RE.search(url_lower):
        return 1  # Mandatory HMO size (5+ bedrooms nationwide)
    return 2      # 3-4 bed properties (additional/selective licensing candidates)


def _normalise_dt(val) -> dt.datetime | None:
    if val is None:
        return None
    if isinstance(val, dt.datetime):
        return val.replace(tzinfo=None) if val.tzinfo else val
    if isinstance(val, str):
        try:
            parsed = dt.datetime.fromisoformat(val)
            return parsed.replace(tzinfo=None) if parsed.tzinfo else parsed
        except ValueError:
            return None
    return None


def select_ordered_locations(
    targets: list[dict],
    crawl_state: dict[str, dict],
    *,
    tier_filter: str = "high_confidence",
    max_locations: int | None = None,
    mode: str = "incremental",
) -> list[dict]:
    """Order scrape targets tier-first, uncrawled-first, stalest-first, then highest priority_score."""
    if tier_filter in ("high_confidence", "active_indexed"):
        allowed = {"high_confidence", "active_indexed"}
    elif tier_filter == "active":
        allowed = {"high_confidence", "active_indexed", "partial_indexed"}
    elif tier_filter == "priority":
        allowed = {"high_confidence", "active_indexed", "partial_indexed", "stale_indexed"}
    elif tier_filter in ("partial_indexed", "stale_indexed", "secondary"):
        allowed = {tier_filter}
    else:
        allowed = {"high_confidence", "active_indexed", "partial_indexed", "stale_indexed", "secondary"}

    filtered = [t for t in targets if t.get("tier", "secondary") in allowed]
    if mode == "incremental":
        councils_with_districts = {
            t.get("council")
            for t in filtered
            if t.get("council") and t.get("district_licences") is not None
        }
        filtered = [
            t
            for t in filtered
            if not (t.get("council") in councils_with_districts and t.get("district_licences") is None)
        ]

    def _sort_key(item: tuple[int, dict]):
        idx, entry = item
        loc = entry["location"]
        tier = entry.get("tier", "secondary")
        state = crawl_state.get(loc) or {}
        last_crawled = _normalise_dt(state.get("last_crawled_at"))
        never_crawled = 0 if last_crawled is None else 1
        crawled_key = last_crawled or dt.datetime.min
        score = float(entry.get("priority_score") or 0.0)
        return (_TIER_RANK.get(tier, 99), never_crawled, crawled_key, -score, idx)

    ordered = [entry for _, entry in sorted(enumerate(filtered), key=_sort_key)]
    if max_locations is not None and max_locations > 0:
        return ordered[:max_locations]
    return ordered


def _is_fresh(last_seen, *, now: dt.datetime, refresh_days: int) -> bool:
    if refresh_days <= 0:
        return False
    ts = _normalise_dt(last_seen)
    if ts is None:
        return False
    return (now - ts) < dt.timedelta(days=refresh_days)


def _needs_touch(last_seen, *, now: dt.datetime, touch_min_age_hours: int) -> bool:
    if touch_min_age_hours <= 0:
        return True
    ts = _normalise_dt(last_seen)
    if ts is None:
        return True
    return (now - ts) >= dt.timedelta(hours=touch_min_age_hours)


class _CombinedKnown:
    """Zero-copy membership view over known DB URLs + URLs already seen in this run."""

    def __init__(self, known: dict, run_seen: set[str]):
        self.known = known
        self.run_seen = run_seen

    def __contains__(self, url: object) -> bool:
        return url in self.known or url in self.run_seen


def url_ids(urls) -> dict[int, str]:
    """{advert id: stored URL} for stored adverts."""
    out: dict[int, str] = {}
    for u in urls:
        i = listing_id_from_url(u)
        if i is not None:
            out[i] = u
    return out


def _new_id_order(i: int, slug_by_id: dict[int, str]) -> tuple:
    """Fetch order for unseen ids: rooms/shares, then 5+ beds, then unknown slugs, then
    3-4 beds; newer (higher) ids first within each."""
    slug = slug_by_id.get(i)
    rank = _priority_score(slug) if slug else 1.5
    return (rank, -i)


def _maybe_save_raw_html(raw_html_dir: Path | None, url: str, html: str | None) -> str | None:
    if html is None:
        return None
    digest = hashlib.sha256(html.encode("utf-8", errors="replace")).hexdigest()
    if raw_html_dir is not None:
        lid = listing_id_from_url(url) or "unknown"
        raw_html_dir.mkdir(parents=True, exist_ok=True)
        out_path = raw_html_dir / f"{lid}_{digest[:12]}.html"
        if not out_path.exists():
            out_path.write_text(html, encoding="utf-8")
    return digest


def scrape_location_by_ids(
    ids: list[int],
    first_page_links: list[str],
    location: str,
    tier: str,
    parser: PropertyParser,
    store: PropertyStore,
    counters: dict,
    *,
    known: dict,
    url_by_id: dict[int, str],
    listing_ids: dict[int, tuple],
    run_seen: set,
    mode: str,
    refetch_days: int,
    touch_min_age_hours: int,
    stop_check=None,
    fetch_links_page=None,
    save_raw_html_dir: Path | None = None,
) -> dict:
    """Fetch only adverts never looked at before, from the search's full id list.

    A known advert costs nothing: the search listing it is enough to bump last_seen. An
    id already found to be a 1-2 bed flat or studio is skipped for good. A stored
    advert is fetched again only once it is older than refetch_days (adverts rarely
    change; 0 never re-fetches)."""
    now = dt.datetime.now()
    slug_by_id = url_ids(first_page_links)
    if fetch_links_page is not None:
        # The id list is in result order, 20 to a page, and each results page carries
        # those adverts' URLs (which say room / studio / beds). One results page tells
        # us about 20 unseen ids, where fetching each advert would take 20 requests.
        def _unseen(i):
            return (i not in url_by_id and listing_ids.get(i) is None and i not in slug_by_id
                    and f"id:{i}" not in run_seen)
        pages = sorted({pos // 20 + 1 for pos, i in enumerate(ids) if _unseen(i)} - {1})
        for page in pages:
            if stop_check and stop_check():
                break
            try:
                slug_by_id.update(url_ids(fetch_links_page(page)))
                counters["result_pages"] = counters.get("result_pages", 0) + 1
            except Exception as e:  # fall back to fetching those adverts one by one
                print(f"Results page {page} for '{location}' failed: {e}")
                break
    to_touch: list[str] = []
    listed_known: list[int] = []
    new_ids: list[int] = []
    for i in ids:
        key = f"id:{i}"
        if key in run_seen:
            counters["deduped"] += 1
            continue
        run_seen.add(key)
        url = url_by_id.get(i)
        if url is not None:
            run_seen.add(url)
            listed_known.append(i)
            if refetch_days > 0 and not _is_fresh(known.get(url), now=now, refresh_days=refetch_days):
                new_ids.append(i)  # stale: fetch it again
                continue
            counters["skipped_fresh"] += 1
            if _needs_touch(known.get(url), now=now, touch_min_age_hours=touch_min_age_hours):
                to_touch.append(url)
                known[url] = now
            continue
        prior = listing_ids.get(i)
        if prior is not None and not prior[1]:
            counters["skipped"] += 1  # looked at before: not a possible HMO
            listed_known.append(i)
            continue
        slug = slug_by_id.get(i)
        if slug is not None and not is_likely_hmo(slug):
            counters["skipped"] += 1  # the first page's link already says 1-2 bed or studio
            store.record_listing_ids([(i, slug, False)], now=now)
            listing_ids[i] = (slug, False)
            continue
        new_ids.append(i)

    new_ids.sort(key=lambda i: _new_id_order(i, slug_by_id))
    updated_here = 0
    stopped = False
    for n, i in enumerate(new_ids, 1):
        if stop_check and stop_check():
            print(f"Stopping mid-location ({location}) cleanly at {n - 1}/{len(new_ids)} new id(s).")
            stopped = True
            break
        try:
            final_url, html = parser.fetch_property_by_id(i)
            run_seen.add(final_url)
            if not is_likely_hmo(final_url):
                counters["skipped"] += 1
                store.record_listing_ids([(i, final_url, False)], now=now)
                listing_ids[i] = (final_url, False)
                continue
            print(f"Processing {location} new {n}/{len(new_ids)}: {final_url}")
            data = parser.parse_property(final_url, html)
            digest = _maybe_save_raw_html(save_raw_html_dir, final_url, html)
            if digest and not data.get("raw_html_sha256"):
                data["raw_html_sha256"] = digest
            store.queue_upsert(data)
            store.record_listing_ids([(i, final_url, True)], now=now)
            listing_ids[i] = (final_url, True)
            known[final_url] = dt.datetime.now()
            url_by_id[i] = final_url
            counters["saved"] += 1
            updated_here += 1
        except ListingGoneError as e:
            print(f"Listing gone ({e.status_code}), skipping without retry: id {i}")
            counters["gone"] += 1
        except Exception as e:
            print(f"Error processing id {i}: {e}")
            counters["errors"] += 1

    if to_touch:
        store.touch_seen(to_touch, now=now)
    store.touch_listed_ids(listed_known, now=now)
    counters["listed_ids"] = counters.get("listed_ids", 0) + len(ids)
    counters["new_ids"] = counters.get("new_ids", 0) + len(new_ids)
    store.record_crawl_state(
        location,
        tier,
        full_crawl=not stopped,  # the id list is the whole result set: a finished one is a full crawl
        pages_scanned=1,
        listings_found=len(ids),
        new_or_updated=updated_here,
        last_status="stopped" if stopped else "ok",
    )
    return {"pages_scanned": 1, "listings_found": len(ids), "new_or_updated": updated_here}


def scrape_location(
    target: dict | str,
    parser: PropertyParser,
    store: PropertyStore,
    counters: dict,
    *,
    session: requests.Session | None = None,
    pacer: AdaptivePacer | None = None,
    known_urls: dict[str, dt.datetime] | None = None,
    seen_this_run: set[str] | None = None,
    mode: str = "incremental",
    refresh_days: int = REFRESH_DAYS,
    touch_min_age_hours: int = TOUCH_MIN_AGE_HOURS,
    known_pages_limit: int = STOP_AFTER_KNOWN_PAGES,
    max_pages: int | None = MAX_PAGES,
    stop_check=None,
    scraper_cls=OpenRentScraper,
    url_by_id: dict[int, str] | None = None,
    listing_ids: dict[int, tuple] | None = None,
    refetch_days: int = REFETCH_DAYS,
    save_raw_html_dir: Path | None = None,
) -> dict:
    """Scrape one location term: from the search's full id list where the page carries one
    (scrape_location_by_ids), else by paging with incremental early-stop."""
    if isinstance(target, str):
        location = target
        tier = "active_indexed"
    else:
        location = target["location"]
        tier = target.get("tier", "secondary")

    print(f"\n--- Scraping location: {location} ({tier}) ---")
    params = DEFAULT_PARAMS.copy()
    params["term"] = location

    scraper = scraper_cls(
        params=params,
        session=session or parser.session,
        pacer=pacer or parser.pacer,
    )
    known = known_urls if known_urls is not None else {}
    run_seen = seen_this_run if seen_this_run is not None else set()
    early_stop = known_pages_limit if mode == "incremental" and known_pages_limit > 0 else None
    effective_max_pages = INCREMENTAL_MAX_PAGES if (mode == "incremental" and max_pages is None) else max_pages
    early_stop_known = _CombinedKnown(known, run_seen) if early_stop else None

    if hasattr(scraper, "scrape_ids") and hasattr(parser, "fetch_property_by_id"):
        try:
            ids, first_links = scraper.scrape_ids(stop_check=stop_check)
        except Exception as e:
            print(f"Failed to fetch the search page for '{location}' after retries: {e}")
            store.record_crawl_state(location, tier, full_crawl=False, pages_scanned=0, listings_found=0,
                                     new_or_updated=0, last_status="error")
            counters["errors"] += 1
            return {"pages_scanned": 0, "listings_found": 0, "new_or_updated": 0}
        if ids is not None:
            return scrape_location_by_ids(
                ids, first_links, location, tier, parser, store, counters,
                known=known,
                url_by_id=url_by_id if url_by_id is not None else url_ids(known),
                listing_ids=listing_ids if listing_ids is not None else store.load_listing_ids(),
                run_seen=run_seen, mode=mode, refetch_days=refetch_days,
                touch_min_age_hours=touch_min_age_hours, stop_check=stop_check,
                fetch_links_page=((lambda page: scraper.get_listing_links(scraper.fetch_search_page(page)))
                                  if hasattr(scraper, "fetch_search_page") else None),
                save_raw_html_dir=save_raw_html_dir,
            )
        print(f"No id list on the search page for '{location}'; falling back to paging.")

    try:
        listing_links = scraper.scrape_all(
            max_pages=effective_max_pages,
            known_urls=early_stop_known,
            stop_after_known_pages=early_stop,
            eligible_fn=is_likely_hmo,
            stop_check=stop_check,
        )
    except Exception as e:
        print(f"Failed to scrape search pages for '{location}' after retries: {e}")
        store.record_crawl_state(
            location,
            tier,
            full_crawl=(mode == "full"),
            pages_scanned=getattr(scraper, "last_pages_scanned", 0),
            listings_found=0,
            new_or_updated=0,
            last_status="error",
        )
        counters["errors"] += 1
        return {"pages_scanned": getattr(scraper, "last_pages_scanned", 0), "listings_found": 0, "new_or_updated": 0}

    pages_scanned = getattr(scraper, "last_pages_scanned", 0)
    if not listing_links:
        print(f"No listings found for {location}.")
        store.record_crawl_state(
            location,
            tier,
            full_crawl=(mode == "full"),
            pages_scanned=pages_scanned,
            listings_found=0,
            new_or_updated=0,
            last_status="ok",
        )
        return {"pages_scanned": pages_scanned, "listings_found": 0, "new_or_updated": 0}

    listing_links.sort(key=_priority_score)
    now = dt.datetime.now()
    to_touch: list[str] = []
    updated_here = 0

    for i, link in enumerate(listing_links, 1):
        if stop_check and stop_check():
            print(f"Stopping mid-location ({location}) cleanly at {i - 1}/{len(listing_links)}.")
            break

        if link in run_seen:
            counters["deduped"] += 1
            continue
        run_seen.add(link)

        if not is_likely_hmo(link):
            counters["skipped"] += 1
            continue

        if mode == "incremental" and link in known and _is_fresh(known[link], now=now, refresh_days=refresh_days):
            counters["skipped_fresh"] += 1
            if _needs_touch(known[link], now=now, touch_min_age_hours=touch_min_age_hours):
                to_touch.append(link)
                known[link] = now
            continue

        print(f"Processing {location} {i}/{len(listing_links)}: {link}")
        try:
            html = parser.fetch_property_page(link)
            data = parser.parse_property(link, html)
            digest = _maybe_save_raw_html(save_raw_html_dir, link, html)
            if digest and not data.get("raw_html_sha256"):
                data["raw_html_sha256"] = digest
            store.queue_upsert(data)
            known[link] = dt.datetime.now()
            counters["saved"] += 1
            updated_here += 1
        except ListingGoneError as e:
            print(f"Listing gone ({e.status_code}), skipping without retry: {link}")
            counters["gone"] += 1
        except Exception as e:
            print(f"Error processing {link}: {e}")
            counters["errors"] += 1

    if to_touch:
        store.touch_seen(to_touch, now=now)

    store.record_crawl_state(
        location,
        tier,
        full_crawl=(mode == "full"),
        pages_scanned=pages_scanned,
        listings_found=len(listing_links),
        new_or_updated=updated_here,
        last_status="stopped" if (stop_check and stop_check()) else "ok",
    )
    return {
        "pages_scanned": pages_scanned,
        "listings_found": len(listing_links),
        "new_or_updated": updated_here,
    }


def write_heartbeat(heartbeat_path: Path, payload: dict) -> None:
    heartbeat_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = heartbeat_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(heartbeat_path)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="OpenRent HMO scraper (Pi-scale incremental/full runner)")
    ap.add_argument("--mode", choices=("incremental", "full"), default="incremental")
    ap.add_argument("--refresh-days", type=int, default=REFRESH_DAYS)
    ap.add_argument("--known-pages", type=int, default=STOP_AFTER_KNOWN_PAGES)
    ap.add_argument("--refetch-days", type=int, default=REFETCH_DAYS,
                    help="Re-fetch a stored advert listed by a search once it is older than this (0: never).")
    ap.add_argument("--delay", type=float, default=REQUEST_DELAY)
    ap.add_argument("--max-runtime-min", type=float, default=None)
    ap.add_argument("--max-locations", type=int, default=None)
    ap.add_argument("--max-pages", type=int, default=MAX_PAGES)
    ap.add_argument(
        "--tier",
        choices=("high_confidence", "active", "priority", "all", "partial_indexed", "stale_indexed", "secondary", "active_indexed"),
        default="high_confidence",
    )
    ap.add_argument("--db", default=OUTPUT_DB)
    ap.add_argument("--targets", default=TARGETS_FILE)
    ap.add_argument("--delta-dir", default=DELTA_DIR)
    ap.add_argument("--no-delta", action="store_true")
    ap.add_argument("--save-raw-html-dir", default=None, help="Optional directory to archive content-addressed raw advert HTML.")
    ap.add_argument("--heartbeat", default=HEARTBEAT_FILE)
    ap.add_argument("--merge-deltas", nargs="+", default=None, help="Merge delta Parquet file(s) into --db and exit.")
    return ap


def run_scraper(args: argparse.Namespace) -> dict:
    if args.merge_deltas:
        paths: list[str] = []
        for pattern in args.merge_deltas:
            matched = sorted(glob.glob(pattern))
            paths.extend(matched if matched else [pattern])
        merged = merge_delta_parquets(args.db, paths)
        print(f"Merged {merged} row(s) from {len(paths)} delta file(s) into {args.db}.")
        return {"merged": merged, "files": len(paths)}

    run_started_wall = dt.datetime.now()
    run_started_mono = time.monotonic()
    deadline_mono = (
        run_started_mono + args.max_runtime_min * 60.0
        if args.max_runtime_min and args.max_runtime_min > 0
        else None
    )

    stop_flag = {"requested": False, "reason": None}

    def _handle_signal(signum, frame):
        stop_flag["requested"] = True
        stop_flag["reason"] = f"signal_{signum}"
        print(f"\nReceived signal {signum}; finishing current step and flushing database...")

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_signal)
    prev_sigint = signal.signal(signal.SIGINT, _handle_signal)

    def _should_stop() -> bool:
        if stop_flag["requested"]:
            return True
        if deadline_mono is not None and time.monotonic() >= deadline_mono:
            stop_flag["requested"] = True
            stop_flag["reason"] = "max_runtime_min"
            print(f"\nReached --max-runtime-min ({args.max_runtime_min}m); stopping cleanly...")
            return True
        return False

    print(f"Starting OpenRent HMO scraper (mode={args.mode}, refresh_days={args.refresh_days}, delay={args.delay}s)...")

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    pacer = AdaptivePacer(base_delay=args.delay)
    parser = PropertyParser(BASE_URL, session=session, pacer=pacer)

    counters = {
        "saved": 0,
        "skipped": 0,
        "skipped_fresh": 0,
        "deduped": 0,
        "gone": 0,
        "errors": 0,
        "locations_attempted": 0,
        "listed_ids": 0,
        "new_ids": 0,
    }
    delta_file_written = None

    try:
        with PropertyStore(args.db, batch_size=BATCH_SIZE) as store:
            known_urls = store.load_known_urls()
            url_by_id = url_ids(known_urls)
            listing_ids = store.load_listing_ids()
            crawl_state = store.get_crawl_state()
            targets = load_target_locations(args.targets, include_secondary=SCRAPE_SECONDARY)
            ordered = select_ordered_locations(
                targets,
                crawl_state,
                tier_filter=args.tier,
                max_locations=args.max_locations,
                mode=args.mode,
            )
            print(f"Loaded {len(known_urls)} known listing(s); queued {len(ordered)} location(s) (tier={args.tier}).")
            if ordered:
                top_preview = ", ".join(
                    f"{e['location']}({e.get('confidence_ceiling') if e.get('confidence_ceiling') is not None else '-'})"
                    for e in ordered[:5]
                )
                print(f"Top priority queue: {top_preview}")

            seen_this_run: set[str] = set()
            for idx, entry in enumerate(ordered, 1):
                if _should_stop():
                    break
                ceil_label = (
                    f", ceiling={entry['confidence_ceiling']:.2f}"
                    if entry.get("confidence_ceiling") is not None
                    else ""
                )
                print(f"\n[{idx}/{len(ordered)}] Queued target: {entry['location']} (tier={entry.get('tier')}{ceil_label})")
                scrape_location(
                    entry,
                    parser,
                    store,
                    counters,
                    session=session,
                    pacer=pacer,
                    known_urls=known_urls,
                    seen_this_run=seen_this_run,
                    mode=args.mode,
                    refresh_days=args.refresh_days,
                    known_pages_limit=args.known_pages,
                    max_pages=args.max_pages,
                    stop_check=_should_stop,
                    url_by_id=url_by_id,
                    listing_ids=listing_ids,
                    refetch_days=args.refetch_days,
                    save_raw_html_dir=Path(args.save_raw_html_dir) if getattr(args, "save_raw_html_dir", None) else None,
                )
                counters["locations_attempted"] += 1
                # Periodic checkpoint every 15 locations instead of committing on every location (saves SD wear)
                if idx % 15 == 0:
                    store.flush()

            store.flush()
            if not args.no_delta:
                delta_name = f"delta_{run_started_wall.strftime('%Y%m%dT%H%M%S')}.parquet"
                delta_path = Path(args.delta_dir) / delta_name
                exported = store.export_delta_parquet(run_started_wall, delta_path)
                if exported > 0:
                    delta_file_written = str(delta_path)
                    print(f"Exported {exported} updated row(s) to {delta_file_written}")

            total_in_db = store.conn.execute("SELECT COUNT(*) FROM properties").fetchone()[0]
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)
        session.close()

    duration_sec = round(time.monotonic() - run_started_mono, 1)
    heartbeat = {
        "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "started_at": run_started_wall.isoformat(),
        "duration_sec": duration_sec,
        "mode": args.mode,
        "tier": args.tier,
        "stop_reason": stop_flag["reason"] or "completed",
        "final_delay_sec": round(pacer.current_delay, 2),
        "total_properties_in_db": int(total_in_db),
        "queued_locations": len(ordered) if "ordered" in locals() else 0,
        "top_targets": [e["location"] for e in ordered[:5]] if "ordered" in locals() else [],
        "delta_file": delta_file_written,
        **counters,
    }
    write_heartbeat(Path(args.heartbeat), heartbeat)

    print("\nScraping completed.")
    print(
        f"Listed ids: {counters['listed_ids']} | results pages: {counters.get('result_pages', 0)} | "
        f"fetched (new or stale): {counters['new_ids']} | "
        f"Saved/updated: {counters['saved']} | skipped_fresh: {counters['skipped_fresh']} | "
        f"deduped: {counters['deduped']} | skipped_unlikely: {counters['skipped']} | "
        f"gone: {counters['gone']} | errors: {counters['errors']} | total_in_db: {total_in_db}"
    )
    return heartbeat


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    run_scraper(args)


if __name__ == "__main__":
    main()
