"""Offline unit tests for simultaneous room-ad aggregation (`room_aggregation.py`)."""

from __future__ import annotations

import pandas as pd

from landlord_radar.room_aggregation import (
    aggregate_simultaneous_room_ads,
    extract_simultaneous_room_signals,
)


def test_simultaneous_room_ads_detects_5plus_and_3plus_clusters() -> None:
    rows = [
        # Landlord A: 5 single rooms at identical cell within 10 days -> mandatory_5plus
        *[
            {
                "listing_id": f"openrent-a{i}",
                "url": f"https://www.openrent.co.uk/{100 + i}",
                "title": f"Room {i} in shared house, Elm Rd",
                "bedrooms": 1,
                "property_type": "Room in shared house",
                "landlord_name": "Alice Landlord",
                "lat": 53.41001,
                "lng": -2.95001,
                "last_seen": f"2026-11-{10 + i:02d} 12:00:00",
                "description": "Double room with lockable door.",
                "features": "[]",
            }
            for i in range(1, 6)
        ],
        # Landlord B: 3 rooms within 20 days -> additional_3_4
        *[
            {
                "listing_id": f"openrent-b{i}",
                "url": f"https://www.openrent.co.uk/{200 + i}",
                "title": f"Double room to rent, Oak Ave",
                "bedrooms": 1,
                "property_type": "Studio / Room",
                "landlord_name": "Bob Owner",
                "lat": 53.42002,
                "lng": -2.96002,
                "last_seen": f"2026-11-{15 + i:02d} 12:00:00",
                "description": "Furnished room.",
                "features": "[]",
            }
            for i in range(1, 4)
        ],
        # PBSA exempt hall: 5 rooms by Unite Students must NOT be flagged
        *[
            {
                "listing_id": f"openrent-pbsa{i}",
                "url": f"https://www.openrent.co.uk/{300 + i}",
                "title": "Purpose-built student hall room",
                "bedrooms": 1,
                "property_type": "Room",
                "landlord_name": "Unite Students",
                "lat": 53.43001,
                "lng": -2.97001,
                "last_seen": f"2026-11-{10 + i:02d} 12:00:00",
                "description": "Accredited student accommodation hall.",
                "features": "[]",
            }
            for i in range(1, 6)
        ],
    ]
    df = pd.DataFrame(rows)
    signals = extract_simultaneous_room_signals(df, window_days=45, min_rooms=3)

    assert signals["openrent-a1"]["simultaneous_room_count"] == 5
    assert signals["openrent-a1"]["simultaneous_hmo_tier"] == "mandatory_5plus"
    assert signals["openrent-b2"]["simultaneous_room_count"] == 3
    assert signals["openrent-b2"]["simultaneous_hmo_tier"] == "additional_3_4"
    assert "openrent-pbsa1" not in signals

    agg = aggregate_simultaneous_room_ads(df)
    pbsa_row = agg[agg["listing_id"] == "openrent-pbsa1"].iloc[0]
    assert pbsa_row["simultaneous_exempt_code"] == "pbsa_or_social_landlord"
    assert pbsa_row["simultaneous_room_count"] == 0
