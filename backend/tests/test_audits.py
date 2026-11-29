"""The audit statistics behave as intended on data where the answer is known."""

import numpy as np
import pandas as pd

from landlord_radar import audits as A


def _homes(landlord_effect: float, area_effect: float, seed: int = 1) -> pd.DataFrame:
    """200 landlords x 4 homes. Each landlord works in one area; flags depend on a
    per-area rate and/or a per-landlord rate."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(200):
        area = g % 10
        area_p = 0.05 + area_effect * (area / 9)
        bad = rng.random() < 0.2
        for h in range(4):
            p = min(area_p + (landlord_effect if bad else 0.0), 0.95)
            rows.append({"landlord": f"L{g}", "postcode_outward": f"A{area}", "council": "C", "bed_band": "5-6",
                         "street_key": f"s{area}", "flagged": rng.random() < p, "n_kinds": 0,
                         "prop_key": f"L{g}-{h}"})
    return pd.DataFrame(rows)


def test_placebo_finds_a_planted_landlord_effect_within_areas():
    r = A.landlord_placebo(_homes(0.6, 0.0), ["postcode_outward"], n_perm=300)
    assert r["stats"]["flagged_pairs"]["p_upper"] < 0.01
    assert r["stats"]["clean_landlords_3plus"]["p_upper"] < 0.01  # good landlords stand out too
    assert r["p_flag_given_other_flagged"] > r["p_flag_given_others_clean"]


def test_area_effect_looks_like_landlords_until_shuffled_within_areas():
    naive_p, within_p = [], []
    for seed in range(12):
        homes = _homes(0.0, 0.7, seed=seed)
        naive_p.append(A.landlord_placebo(homes, [], n_perm=200, seed=seed)["stats"]["flagged_pairs"]["p_upper"])
        within_p.append(A.landlord_placebo(homes, ["postcode_outward"], n_perm=200, seed=seed)["stats"]["flagged_pairs"]["p_upper"])
    assert max(naive_p) < 0.01                                    # spurious "landlord" signal every time
    assert sum(p < 0.05 for p in within_p) <= 3                   # at chance once areas are held fixed


def test_permutation_keeps_rows_within_their_stratum():
    strata = np.array([0, 0, 1, 1, 1, 2])
    perm = A._permute_within(strata, np.random.default_rng(0))
    assert sorted(perm) == list(range(6)) and (strata[perm] == strata).all()


def test_negative_controls_catch_an_impossible_finding():
    df = pd.DataFrame({
        "listing_id": ["a", "b", "c"], "bedrooms": [2, 6, 3], "max_tenants": [None, None, None],
        "mandatory_any": [True, True, False], "additional_any": [False, False, False],
        "matched_licence": [False, False, True], "licence_any": [True, True, True],
        "street_dwellings": [10, 0, 5], "licence_strong_text": [False, True, False],
    })
    nc = A.negative_controls(df)
    assert nc["mandatory_on_1_2_bed"]["hits"] == 1 and not nc["mandatory_on_1_2_bed"]["ok"]
    assert nc["no_licence_on_licence_matched_home"]["hits"] == 1
    assert nc["strong_street_claim_on_unknown_street"]["hits"] == 1


def test_wilson_interval():
    lo, hi = A.wilson(29, 100)
    assert lo < 0.29 < hi and A.wilson(0, 0) is None
