# storage.py
import datetime
import json
from pathlib import Path
import duckdb


PROPERTIES_SCHEMA_SQL = '''
    CREATE TABLE IF NOT EXISTS properties (
        url VARCHAR PRIMARY KEY,
        title VARCHAR,
        price VARCHAR,
        location VARCHAR,
        bedrooms INTEGER,
        bathrooms INTEGER,
        property_type VARCHAR,
        description VARCHAR,
        features VARCHAR,
        date_available VARCHAR,
        is_hmo BOOLEAN,
        landlord_id VARCHAR,
        landlord_name VARCHAR,
        lat DOUBLE,
        lng DOUBLE,
        epc_rating VARCHAR,
        raw_html_sha256 VARCHAR,
        last_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
'''

CRAWL_STATE_SCHEMA_SQL = '''
    CREATE TABLE IF NOT EXISTS crawl_state (
        location VARCHAR PRIMARY KEY,
        tier VARCHAR,
        last_crawled_at TIMESTAMP,
        last_full_crawled_at TIMESTAMP,
        pages_scanned INTEGER DEFAULT 0,
        listings_found INTEGER DEFAULT 0,
        new_or_updated INTEGER DEFAULT 0,
        last_status VARCHAR DEFAULT 'ok'
    )
'''

# Every advert id a search has listed and we have looked at, eligible or not, so an
# id is fetched once: a 1-2 bed flat or studio is recorded here and never fetched
# again, and a known advert is recognised by id even if its URL slug changes.
LISTING_IDS_SCHEMA_SQL = '''
    CREATE TABLE IF NOT EXISTS listing_ids (
        id BIGINT PRIMARY KEY,
        url VARCHAR,
        eligible BOOLEAN,
        first_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        last_listed TIMESTAMP
    )
'''

UPSERT_PROPERTY_SQL = '''
    INSERT INTO properties (
        url, title, price, location, bedrooms, bathrooms,
        property_type, description, features, date_available, is_hmo,
        landlord_id, landlord_name, lat, lng, epc_rating, raw_html_sha256, last_seen
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT (url) DO UPDATE SET
        title=excluded.title,
        price=excluded.price,
        location=excluded.location,
        bedrooms=excluded.bedrooms,
        bathrooms=excluded.bathrooms,
        property_type=excluded.property_type,
        description=excluded.description,
        features=excluded.features,
        date_available=excluded.date_available,
        is_hmo=excluded.is_hmo,
        landlord_id=excluded.landlord_id,
        landlord_name=excluded.landlord_name,
        lat=excluded.lat,
        lng=excluded.lng,
        epc_rating=excluded.epc_rating,
        raw_html_sha256=COALESCE(excluded.raw_html_sha256, properties.raw_html_sha256),
        last_seen=excluded.last_seen
'''


def ensure_schema(conn: duckdb.DuckDBPyConnection) -> None:
    """Create tables and apply idempotent column migrations."""
    conn.execute(PROPERTIES_SCHEMA_SQL)
    # Additive migration for a database created before these columns existed -
    # CREATE TABLE IF NOT EXISTS above is a no-op against an already-created
    # table, so an existing hmo_properties.db needs these added explicitly.
    conn.execute('ALTER TABLE properties ADD COLUMN IF NOT EXISTS landlord_id VARCHAR')
    conn.execute('ALTER TABLE properties ADD COLUMN IF NOT EXISTS landlord_name VARCHAR')
    conn.execute('ALTER TABLE properties ADD COLUMN IF NOT EXISTS lat DOUBLE')
    conn.execute('ALTER TABLE properties ADD COLUMN IF NOT EXISTS lng DOUBLE')
    conn.execute('ALTER TABLE properties ADD COLUMN IF NOT EXISTS epc_rating VARCHAR')
    conn.execute('ALTER TABLE properties ADD COLUMN IF NOT EXISTS raw_html_sha256 VARCHAR')
    conn.execute(CRAWL_STATE_SCHEMA_SQL)
    conn.execute(LISTING_IDS_SCHEMA_SQL)


def init_db(db_path):
    """Initialise the DuckDB database and return an open connection."""
    conn = duckdb.connect(str(db_path))
    ensure_schema(conn)
    return conn


def _row_tuple(data: dict, now: datetime.datetime | None = None) -> tuple:
    ts = now or data.get("last_seen") or datetime.datetime.now()
    features_val = data.get("features", [])
    features_json = features_val if isinstance(features_val, str) else json.dumps(features_val)
    return (
        data.get("url"),
        data.get("title"),
        data.get("price"),
        data.get("location"),
        data.get("bedrooms"),
        data.get("bathrooms"),
        data.get("property_type"),
        data.get("description"),
        features_json,
        data.get("date_available"),
        data.get("is_hmo"),
        data.get("landlord_id"),
        data.get("landlord_name"),
        data.get("lat"),
        data.get("lng"),
        data.get("epc_rating"),
        data.get("raw_html_sha256"),
        ts,
    )


def save_property(db_path, data):
    """Upsert a single property record (legacy standalone helper)."""
    now = datetime.datetime.now()
    with duckdb.connect(str(db_path)) as conn:
        ensure_schema(conn)
        conn.execute(UPSERT_PROPERTY_SQL, _row_tuple(data, now=now))


def load_all_properties(db_path):
    """Return all property rows as a list of dicts."""
    with duckdb.connect(str(db_path)) as conn:
        return conn.execute("SELECT * FROM properties").fetchdf().to_dict('records')


UPSERT_CRAWL_STATE_SQL = '''
    INSERT INTO crawl_state (
        location, tier, last_crawled_at, last_full_crawled_at,
        pages_scanned, listings_found, new_or_updated, last_status
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT (location) DO UPDATE SET
        tier=excluded.tier,
        -- An 'error' or 'stopped' crawl did not finish the location: keep the last
        -- completed crawl's time so the stalest-first queue retries it next run.
        last_crawled_at=CASE WHEN excluded.last_status = 'ok'
                             THEN excluded.last_crawled_at ELSE crawl_state.last_crawled_at END,
        last_full_crawled_at=COALESCE(excluded.last_full_crawled_at, crawl_state.last_full_crawled_at),
        pages_scanned=excluded.pages_scanned,
        listings_found=excluded.listings_found,
        new_or_updated=excluded.new_or_updated,
        last_status=excluded.last_status
'''


class PropertyStore:
    """Persistent, batched DuckDB store for scraper runs."""

    def __init__(self, db_path, batch_size: int = 100):
        self.db_path = str(db_path)
        self.batch_size = max(1, int(batch_size))
        self.conn = init_db(self.db_path)
        self._pending: list[tuple] = []
        self._pending_crawl_state: dict[str, tuple] = {}

    def close(self) -> None:
        self.flush()
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def load_known_urls(self) -> dict[str, datetime.datetime]:
        """Return {url: last_seen} for all currently stored listings."""
        rows = self.conn.execute("SELECT url, last_seen FROM properties").fetchall()
        return {url: last_seen for url, last_seen in rows if url}

    def load_listing_ids(self) -> dict[int, tuple[str | None, bool]]:
        """{advert id: (url, eligible)} for every id looked at so far."""
        rows = self.conn.execute("SELECT id, url, eligible FROM listing_ids").fetchall()
        return {int(i): (u, bool(e)) for i, u, e in rows}

    def record_listing_ids(self, rows: list[tuple[int, str | None, bool]],
                           now: datetime.datetime | None = None) -> int:
        """Insert or update (id, url, eligible); last_listed is when a search last listed it."""
        if not rows:
            return 0
        ts = now or datetime.datetime.now()
        self.conn.executemany(
            """
            INSERT INTO listing_ids (id, url, eligible, first_seen, last_listed) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT (id) DO UPDATE SET url = coalesce(excluded.url, listing_ids.url),
                eligible = excluded.eligible, last_listed = excluded.last_listed
            """,
            [(int(i), u, bool(e), ts, ts) for i, u, e in rows],
        )
        return len(rows)

    def touch_listed_ids(self, ids: list[int], now: datetime.datetime | None = None) -> int:
        """Mark ids a search listed again (no fetch)."""
        ids = [int(i) for i in dict.fromkeys(ids)]
        if not ids:
            return 0
        ts = now or datetime.datetime.now()
        self.conn.executemany("UPDATE listing_ids SET last_listed = ? WHERE id = ?", [(ts, i) for i in ids])
        return len(ids)

    def queue_upsert(self, data: dict) -> int:
        """Buffer a property row and flush automatically when batch_size is reached."""
        self._pending.append(_row_tuple(data))
        if len(self._pending) >= self.batch_size:
            return self.flush()
        return 0

    def flush(self) -> int:
        """Write buffered property rows and crawl_state updates in a single transaction."""
        if not self._pending and not self._pending_crawl_state:
            return 0
        rows = self._pending
        state_rows = list(self._pending_crawl_state.values())
        self._pending = []
        self._pending_crawl_state = {}
        self.conn.begin()
        try:
            if rows:
                self.conn.executemany(UPSERT_PROPERTY_SQL, rows)
            if state_rows:
                self.conn.executemany(UPSERT_CRAWL_STATE_SQL, state_rows)
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        return len(rows)

    def touch_seen(self, urls: list[str], now: datetime.datetime | None = None) -> int:
        """Update last_seen for known URLs skipped due to freshness TTL."""
        unique_urls = [u for u in dict.fromkeys(urls) if u]
        if not unique_urls:
            return 0
        ts = now or datetime.datetime.now()
        self.conn.begin()
        try:
            self.conn.executemany(
                "UPDATE properties SET last_seen = ? WHERE url = ?",
                [(ts, url) for url in unique_urls],
            )
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        return len(unique_urls)

    def get_crawl_state(self) -> dict[str, dict]:
        """Return {location: state_dict} for all recorded crawl targets."""
        rows = self.conn.execute(
            """
            SELECT location, tier, last_crawled_at, last_full_crawled_at,
                   pages_scanned, listings_found, new_or_updated, last_status
            FROM crawl_state
            """
        ).fetchall()
        out = {
            loc: {
                "location": loc,
                "tier": tier,
                "last_crawled_at": last_crawled_at,
                "last_full_crawled_at": last_full_crawled_at,
                "pages_scanned": pages_scanned,
                "listings_found": listings_found,
                "new_or_updated": new_or_updated,
                "last_status": last_status,
            }
            for (
                loc,
                tier,
                last_crawled_at,
                last_full_crawled_at,
                pages_scanned,
                listings_found,
                new_or_updated,
                last_status,
            ) in rows
        }
        for loc, (
            _loc,
            tier,
            ts,
            full_ts,
            pages_scanned,
            listings_found,
            new_or_updated,
            last_status,
        ) in self._pending_crawl_state.items():
            prev = out.get(loc) or {}
            out[loc] = {
                "location": loc,
                "tier": tier,
                "last_crawled_at": ts if ts is not None else prev.get("last_crawled_at"),
                "last_full_crawled_at": full_ts if full_ts is not None else prev.get("last_full_crawled_at"),
                "pages_scanned": pages_scanned,
                "listings_found": listings_found,
                "new_or_updated": new_or_updated,
                "last_status": last_status,
            }
        return out

    def record_crawl_state(
        self,
        location: str,
        tier: str,
        *,
        full_crawl: bool = False,
        pages_scanned: int = 0,
        listings_found: int = 0,
        new_or_updated: int = 0,
        last_status: str = "ok",
        crawled_at: datetime.datetime | None = None,
    ) -> None:
        """Buffer the outcome of crawling a location; written on next flush() or close().

        last_crawled_at records the last *completed* crawl: a location that errored or was
        cut off by --max-runtime-min keeps its previous time (NULL if it never finished),
        so select_ordered_locations puts it at the front of the next run rather than the back.
        """
        ts = crawled_at or datetime.datetime.now()
        complete = last_status == "ok"
        full_ts = ts if (full_crawl and complete) else None
        if not complete:
            ts = None
        self._pending_crawl_state[location] = (
            location,
            tier,
            ts,
            full_ts,
            pages_scanned,
            listings_found,
            new_or_updated,
            last_status,
        )

    def export_delta_parquet(self, since_ts: datetime.datetime, out_path) -> int:
        """Export rows updated since since_ts to Parquet. Returns exported row count."""
        self.flush()
        count = self.conn.execute(
            "SELECT COUNT(*) FROM properties WHERE last_seen >= ?",
            [since_ts],
        ).fetchone()[0]
        if not count:
            return 0
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_file = out_file.with_suffix(".parquet.tmp")
        self.conn.execute(
            f"COPY (SELECT * FROM properties WHERE last_seen >= ?) TO '{str(tmp_file).replace(chr(39), chr(39)*2)}' (FORMAT PARQUET, COMPRESSION ZSTD)",
            [since_ts],
        )
        tmp_file.replace(out_file)
        return int(count)


def merge_delta_parquets(db_path, delta_paths) -> int:
    """Merge delta Parquet files into db_path, preserving the newest last_seen per URL."""
    paths = [str(Path(p)) for p in delta_paths if Path(p).exists()]
    if not paths:
        return 0
    with duckdb.connect(str(db_path)) as conn:
        ensure_schema(conn)
        conn.begin()
        try:
            merged_total = 0
            for path in paths:
                quoted = path.replace("'", "''")
                row_count = conn.execute(f"SELECT COUNT(*) FROM read_parquet('{quoted}')").fetchone()[0]
                if not row_count:
                    continue
                cols = {r[0] for r in conn.execute(f"DESCRIBE SELECT * FROM read_parquet('{quoted}')").fetchall()}
                raw_sha_sel = "raw_html_sha256" if "raw_html_sha256" in cols else "NULL::VARCHAR AS raw_html_sha256"
                conn.execute(
                    f'''
                    INSERT INTO properties (
                        url, title, price, location, bedrooms, bathrooms,
                        property_type, description, features, date_available, is_hmo,
                        landlord_id, landlord_name, lat, lng, epc_rating, raw_html_sha256, last_seen
                    )
                    SELECT
                        url, title, price, location, bedrooms, bathrooms,
                        property_type, description, features, date_available, is_hmo,
                        landlord_id, landlord_name, lat, lng, epc_rating, {raw_sha_sel}, last_seen
                    FROM read_parquet('{quoted}')
                    ON CONFLICT (url) DO UPDATE SET
                        title=excluded.title,
                        price=excluded.price,
                        location=excluded.location,
                        bedrooms=excluded.bedrooms,
                        bathrooms=excluded.bathrooms,
                        property_type=excluded.property_type,
                        description=excluded.description,
                        features=excluded.features,
                        date_available=excluded.date_available,
                        is_hmo=excluded.is_hmo,
                        landlord_id=excluded.landlord_id,
                        landlord_name=excluded.landlord_name,
                        lat=excluded.lat,
                        lng=excluded.lng,
                        epc_rating=excluded.epc_rating,
                        raw_html_sha256=COALESCE(excluded.raw_html_sha256, properties.raw_html_sha256),
                        last_seen=excluded.last_seen
                    WHERE excluded.last_seen >= properties.last_seen OR properties.last_seen IS NULL
                    '''
                )
                merged_total += int(row_count)
            conn.commit()
            return merged_total
        except Exception:
            conn.rollback()
            raise
