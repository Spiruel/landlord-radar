"""Advert photo fingerprints, for telling whether two adverts show the same home.

Two adverts on one street by different names count as one home only if their names or
photos overlap (street_identity.possibly_same_home). A photo is kept as a 64-bit
difference hash (dHash): resizing and recompression move only a few bits, so near
copies sit within street_identity.PHOTO_HASH_MAX_BITS of each other.

Fetching is done by scripts/hash_advert_photos.py into the advert_photo_hashes table
(a snapshot store, invariant 7); the export only reads it.
"""

from __future__ import annotations

from typing import Any

TABLE_SQL = (
    "CREATE TABLE IF NOT EXISTS advert_photo_hashes ("
    "listing_id VARCHAR, idx INTEGER, dhash BIGINT, photo_url VARCHAR, fetched_at TIMESTAMP)"
)


def dhash(image: Any) -> int:
    """64-bit difference hash of a PIL image, as a signed integer (DuckDB BIGINT)."""
    from PIL import Image

    g = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    px = list(g.getdata())
    bits = 0
    for row in range(8):
        for col in range(8):
            bits = (bits << 1) | (1 if px[row * 9 + col] > px[row * 9 + col + 1] else 0)
    return bits - (1 << 64) if bits >= (1 << 63) else bits


def load_hashes(conn: Any) -> dict[str, list[int]]:
    """listing id -> its photos' hashes (empty when fetched with none; absent when never
    fetched). Missing table: nothing known."""
    try:
        rows = conn.execute("SELECT listing_id, dhash FROM advert_photo_hashes").fetchall()
    except Exception:
        return {}
    out: dict[str, list[int]] = {}
    for lid, h in rows:
        out.setdefault(str(lid), [])
        if h is not None:
            out[str(lid)].append(int(h))
    return out
