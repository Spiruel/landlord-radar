"""Offline unit tests for GOV.UK FTT RRO parsing and street enrichment evaluation."""

from __future__ import annotations

import pandas as pd

from landlord_radar.ftt_validation import evaluate_openrent_against_ftt, parse_ftt_decision_record


def test_parse_ftt_decision_record_and_enrichment() -> None:
    rec = parse_ftt_decision_record(
        {
            "title": "90 Wellington Road, Fallowfield, Manchester, M14 6BL: MAN/00BN/HMF/2019/0044",
            "link": "/residential-property-tribunal-decisions/test-wellington",
            "public_timestamp": "2021-10-28T14:10:48Z",
        }
    )
    assert rec is not None
    assert rec["case_ref"] == "MAN/00BN/HMF/2019/0044"
    assert rec["postcode_full"] == "M14 6BL"
    assert rec["postcode_outward"] == "M14"
    assert rec["street_key"] == "wellington rd"

    ftt_df = pd.DataFrame([rec])
    listings_df = pd.DataFrame([
        {"listing_id": "1", "location": "Wellington Road, M14", "full_postcode": "M14 6BL"},
        {"listing_id": "2", "location": "Random Avenue, M1", "full_postcode": "M1 1AA"},
        {"listing_id": "3", "location": "Quiet Close, SW1", "full_postcode": "SW1 1AA"},
        {"listing_id": "4", "location": "Other Lane, L1", "full_postcode": "L1 1AA"},
    ])
    summary = evaluate_openrent_against_ftt(listings_df, [0.91, 0.20, 0.15, 0.10], ftt_df)
    assert summary["matched_street_listings"] == 1
    assert summary["matched_postcode_listings"] == 1
    assert summary["street_roc_auc"] == 1.0
    assert summary["mean_prob_ftt_street"] == 0.91
