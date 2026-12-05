"""Audit checks report when they can't tell anything (placebo power, untested controls)
and label Street View outcomes by what each finding claims."""

import pandas as pd

from landlord_radar import audits as A


def _props(n_landlords: int, homes_each: int, strata):
    rows = []
    for i in range(n_landlords):
        for j in range(homes_each):
            rows.append({"landlord": f"l{i}", "flagged": j == 0, "n_kinds": 1, "s": strata(i, j)})
    return pd.DataFrame(rows)


def test_shuffle_within_one_landlord_strata_is_reported_powerless():
    # Every stratum holds one landlord's homes only: a shuffle moves nothing between landlords.
    p = _props(30, 3, lambda i, j: f"street{i}")
    r = A.landlord_placebo(p, ["s"], n_perm=50)
    assert r["power"]["n_strata_mixed"] == 0 and r["power"]["powered"] is False


def test_shuffle_across_landlords_has_power():
    p = _props(40, 3, lambda i, j: f"council{i % 2}")
    r = A.landlord_placebo(p, ["s"], n_perm=200)
    assert r["power"]["share_homes_in_mixed_strata"] == 1.0


def test_identity_label_follows_the_finding():
    lic = {"flag_kinds": ["no_licence_mandatory"],
           "calibrated_flags": [{"kind": "no_licence_mandatory", "scope": "licence", "status": "active",
                                 "p_identity": 0.8, "p_breach": 0.9, "p_joint": 0.72}]}
    sv = {"status": "confirmed_match", "has_exterior_photo": True, "p_identity_before": 0.8,
          "match_source": "street_sweep", "door_licensed": False}
    # Street View landed on a different, unlicensed house: right for a licence finding.
    assert A.identity_label({**lic, "sv_verification": sv})[1] is True
    assert A.identity_label({**lic, "sv_verification": {**sv, "door_licensed": True}})[1] is False
    assert A.identity_label({**lic, "sv_verification": {**sv, "door_licensed": None}}) is None
    house = {"flag_kinds": ["mees_breach"],
             "calibrated_flags": [{"kind": "mees_breach", "scope": "door", "status": "active",
                                   "p_identity": 0.8, "p_breach": 0.9, "p_joint": 0.72}]}
    # The same match is wrong for a finding from the first suggested house's records.
    assert A.identity_label({**house, "sv_verification": sv})[1] is False
    assert A.identity_label({**house, "sv_verification": {**sv, "match_source": "photo"}})[1] is True


def test_identity_label_reads_a_held_back_licence_finding_as_a_licence_finding():
    # Held back after Street View: no flag_kinds and no active flag, only struck ones.
    held = {"calibrated_flags": [{"kind": "no_licence_mandatory", "scope": "licence", "status": "refuted",
                                  "p_identity": 0.1, "p_breach": 0.9, "p_joint": 0.09}],
            "sv_verification": {"status": "confirmed_match", "has_exterior_photo": True,
                                "p_identity_before": 0.8, "match_source": "photo", "door_licensed": True}}
    assert A.identity_label(held) == (0.8, False, "licence")
    struck = {"calibrated_flags": [], "struck_flags": held["calibrated_flags"],
              "sv_verification": held["sv_verification"]}
    assert A.identity_label(struck) == (0.8, False, "licence")


def test_untested_negative_control_is_said_so():
    report = {"negative_controls": {"no_licence_on_licence_matched_home": {"n": 0, "hits": 0, "ok": True},
                                    "mandatory_on_1_2_bed": {"n": 10, "hits": 0, "ok": True}}}
    card = next(c for c in A.public_summary(report)["cards"] if c["id"] == "negative_controls")
    assert "nothing to test" in card["result"]
    assert any("not tested" in i["label"] for i in card["items"])
