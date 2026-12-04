"""Scraped adverts per council (webapp.scrape_coverage_by_council) agree with the
council each advert gets one at a time (_CouncilResolver)."""

from __future__ import annotations

import datetime as dt

from landlord_radar.store import connect
from landlord_radar.webapp import _CouncilResolver, scrape_coverage_by_council


def _store():
    conn = connect(":memory:")
    conn.execute("CREATE TABLE epc_postcode_council (postcode VARCHAR, council VARCHAR, n BIGINT)")
    conn.executemany(
        "INSERT INTO epc_postcode_council VALUES (?, ?, ?)",
        [
            ("AA1 1AA", "Alpha", 50),   # AA1 is all Alpha: the district decides
            ("AA1 1AB", "Alpha", 30),
            ("BB2 1AA", "Beta", 40),    # BB2 is split: only a postcode or street decides
            ("BB2 2AA", "Gamma", 40),
            ("BB2 3AA", "Gamma", 10),
        ],
    )
    conn.executemany(
        "INSERT INTO epc_records (lmk_key, street_key, postcode_outward, postcode_inward) VALUES (?, ?, ?, ?)",
        [
            ("e1", "gamma road", "BB2", "2AA"),
            ("e2", "gamma road", "BB2", "3AA"),
            ("e3", "mixed lane", "BB2", "1AA"),
            ("e4", "mixed lane", "BB2", "2AA"),
        ],
    )
    seen = dt.date(2026, 12, 1)
    adverts = [
        ("l1", "AA1", "1AA", "any street"),   # full postcode
        ("l2", "AA1", None, "any street"),    # district
        ("l3", "BB2", "1AA", "mixed lane"),   # full postcode in a split district
        ("l4", "BB2", None, "gamma road"),    # street
        ("l5", "BB2", None, "mixed lane"),    # split district, split street: unresolved
        ("l6", "ZZ9", None, "nowhere"),       # no certificates at all: unresolved
    ]
    conn.executemany(
        "INSERT INTO listings (listing_id, seen, postcode_outward, postcode_inward, street_key) VALUES (?, ?, ?, ?, ?)",
        [(lid, seen, ow, iw, st) for lid, ow, iw, st in adverts],
    )
    # An older observation of l1 elsewhere must not count twice.
    conn.execute(
        "INSERT INTO listings (listing_id, seen, postcode_outward, postcode_inward, street_key) VALUES (?, ?, ?, ?, ?)",
        ["l1", seen - dt.timedelta(days=30), "BB2", "1AA", "mixed lane"],
    )
    return conn, adverts


def test_bulk_counts_match_the_per_advert_resolver():
    conn, adverts = _store()
    resolver = _CouncilResolver(conn)
    expected: dict[str, int] = {}
    unresolved = 0
    for _lid, ow, iw, st in adverts:
        c = resolver.resolve(ow, iw, st)
        if c:
            expected[c] = expected.get(c, 0) + 1
        else:
            unresolved += 1

    cov = scrape_coverage_by_council(conn, resolver)

    assert {c["council"]: c["n_listings"] for c in cov["by_council"]} == expected == {"Alpha": 2, "Beta": 1, "Gamma": 1}
    assert cov["unresolved_listings"] == unresolved == 2
    assert cov["total_listings"] == 6
    assert [c["council"] for c in cov["by_council"]][0] == "Alpha"  # largest first
