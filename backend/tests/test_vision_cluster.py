"""Street View narrowing the advert to a run of next-door houses raises identity, below a single match."""

import json

from landlord_radar.calibration import (
    CLUSTER_P_MAX,
    vision_posterior_identity,
    prettify_property_text,
    recalibrate_property,
    vision_cluster_identity,
)
from landlord_radar.normalise import display_address, display_street
from landlord_radar.streetview import SweepFrontage, best_door_cluster, candidate_posterior
from test_calibration import _base_prop


def _v(door: int, sim: float, street: str = "oak rd", step: int = 2) -> SweepFrontage:
    return SweepFrontage(panoid="p", lat=0, lng=0, heading_deg=0, similarity=sim, orb_inliers=0, image_path=None,
                         door=door, address=f"{door} Oak Road", street_key=street, postcode_outward="L6", step=step)


def test_posterior_follows_the_scores_and_sums_to_one():
    post = candidate_posterior([_v(1, 0.70), _v(3, 0.60), _v(5, 0.50)])
    assert abs(sum(post) - 1) < 1e-9 and post[0] > post[1] > post[2]


def test_run_takes_next_door_houses_only():
    views = [_v(10, 0.80), _v(12, 0.82), _v(14, 0.79), _v(16, 0.50), _v(20, 0.85), _v(11, 0.84)]
    run = best_door_cluster(views, candidate_posterior(views))
    doors = sorted(views[i].door for i in run)
    # 20 is high but 18 wasn't viewed, so it can't join 14-16; 11 is across the road.
    assert doors == [10, 12, 14]


def test_consecutive_street_runs_step_by_one():
    views = [_v(d, s, step=1) for d, s in [(4, 0.5), (5, 0.8), (6, 0.8), (7, 0.8), (8, 0.5)]]
    run = best_door_cluster(views, candidate_posterior(views))
    assert sorted(views[i].door for i in run) == [5, 6, 7]


def _sv(mass=0.8, n=8, licensed=False, below_e=False, status="ambiguous_terrace", others_licensed=False):
    cluster = {"doors": [12, 14, 16], "addresses": ["12 Oak Road", "14 Oak Road", "16 Oak Road"], "street_key": "oak rd",
               "mass": mass, "any_licensed": licensed, "all_below_e": below_e}
    run = [{"door": d, "posterior": mass / 3, "licensed": licensed, "epc_band": "F" if below_e else "C"} for d in (12, 14, 16)]
    rest = [{"door": 20 + 2 * i, "posterior": (1 - mass) / max(n - 3, 1), "licensed": others_licensed, "epc_band": "C"}
            for i in range(n - 3)]
    return {"status": status, "has_exterior_photo": True, "door_licensed": False, "evidence_summary": "",
            "candidate_cluster": json.dumps({"n_candidates": n, "cluster": cluster, "candidates": run + rest})}


def test_unlicensed_run_raises_identity_but_stays_below_a_single_match():
    p, note = vision_cluster_identity(_sv(), p_old=0.40, p_in_set=0.60, requirement="unlicensed")
    assert abs(p - (0.48 + 0.52 * 0.40)) < 1e-3  # M = 0.6 * 0.8
    assert "12-16 Oak Road" in note and "None of these 3 houses holds a council licence" in note
    p_hi, _ = vision_cluster_identity(_sv(mass=0.99), p_old=0.9, p_in_set=1.0, requirement="unlicensed")
    assert p_hi == CLUSTER_P_MAX < 0.95


def test_run_does_not_count_when_it_cannot_carry_the_finding():
    assert vision_cluster_identity(_sv(licensed=True), p_old=0.4, p_in_set=0.6, requirement="unlicensed") is None
    assert vision_cluster_identity(_sv(n=4), p_old=0.4, p_in_set=0.6, requirement="unlicensed") is None
    assert vision_cluster_identity(_sv(mass=0.3), p_old=0.4, p_in_set=0.6, requirement="unlicensed") is None
    assert vision_cluster_identity(_sv(), p_old=0.4, p_in_set=0.6, requirement="below_e") is None


def test_recalibration_uses_the_run_for_licence_findings():
    flags = dict(street_alternative_status="neutral", top_p_identity=0.5, street_sweep={"p_street": 0.95},
                 flag_kinds=["no_licence_selective"],
                 reasons_parsed=[{"kind": "no_licence_selective", "qualifier": "street-level", "score": 0.45}])
    base = recalibrate_property(_base_prop(sv_verification={**_sv(), "candidate_cluster": None}, **flags), "2026-11-17")
    lifted = recalibrate_property(_base_prop(sv_verification=_sv(), **flags), "2026-11-17")
    b = next(f for f in base["calibrated_flags"] if f["kind"] == "no_licence_selective")
    a = next(f for f in lifted["calibrated_flags"] if f["kind"] == "no_licence_selective")
    assert 0.5 < a["p_identity"] <= 0.95 and a["p_identity"] > b["p_identity"] and a["identity_note"] and not b["identity_note"]
    confirmed = recalibrate_property(_base_prop(sv_verification={**_sv(), "status": "confirmed_match"}, **flags),
                                     "2026-11-17")
    c = next(f for f in confirmed["calibrated_flags"] if f["kind"] == "no_licence_selective")
    assert c["p_identity"] >= 0.95 > a["p_identity"]


def test_mees_finding_survives_a_refuted_house_when_the_whole_run_is_below_e():
    flags = dict(street_alternative_status="neutral", top_p_identity=0.7, flag_kinds=["mees_breach"],
                 reasons_parsed=[{"kind": "mees_breach", "qualifier": "geo", "score": 0.6}])
    sv = _sv(below_e=True, status="refuted_wrong_uprn")
    res = recalibrate_property(_base_prop(sv_verification=sv, **flags), "2026-11-17")
    assert "mees_breach" in res["flag_kinds"]
    f = next(f for f in res["calibrated_flags"] if f["kind"] == "mees_breach")
    assert 0.05 < f["p_identity"] <= CLUSTER_P_MAX


def test_street_names_are_written_out_in_public_text():
    assert display_street("all hallows rd", "All Hallows Road, BS5") == "All Hallows Road"
    assert display_street("long down ave") == "Long Down Avenue"
    assert display_street("st johns rd") == "St Johns Road"
    assert display_address("108 JELLICOE AVENUE, STOKE GIFFORD, BS34 8RY") == "108 Jellicoe Avenue, Stoke Gifford, BS34 8RY"
    p = {"street_key": "oakfield rd", "address": "Oakfield Road, L6", "epc_address": "12 OAKFIELD ROAD",
         "url": "https://x/oakfield rd", "street_alternative_note": "Checked all 120 building(s) on oakfield rd.",
         "evidence": ["4 room-ads on oakfield rd (L6)"], "sv_verification": {"contrast_address": "14 OAKFIELD ROAD"}}
    prettify_property_text(p)
    assert p["street_alternative_note"] == "Checked all 120 building(s) on Oakfield Road."
    assert p["evidence"] == ["4 room-ads on Oakfield Road (L6)"]
    assert p["epc_address"] == "12 Oakfield Road" and p["sv_verification"]["contrast_address"] == "14 Oakfield Road"
    assert p["street_key"] == "oakfield rd" and p["url"] == "https://x/oakfield rd"


def test_photo_probabilities_weight_every_viewed_house():
    # Run of three unlicensed houses holds 80%; the other five houses are licensed.
    p, note = vision_posterior_identity(_sv(others_licensed=True), p_old=0.40, p_in_set=0.60, requirement="unlicensed")
    assert abs(p - (0.6 * 0.8 + 0.4 * 0.40)) < 1e-3 and "12-16 Oak Road" in note
    # Every viewed house unlicensed: holds whichever house it is, however vague the photo.
    p_all, _ = vision_posterior_identity(_sv(mass=0.5), p_old=0.40, p_in_set=0.60, requirement="unlicensed")
    assert abs(p_all - (0.6 + 0.4 * 0.40)) < 1e-3


def test_a_run_with_a_licensed_house_still_counts_in_proportion():
    # The run (80%) is licensed; the other houses (20%) aren't: only their share counts.
    p, note = vision_posterior_identity(_sv(licensed=True), p_old=0.40, p_in_set=0.60, requirement="unlicensed")
    assert abs(p - (0.6 * 0.2 + 0.4 * 0.40)) < 1e-3
    assert "80% falls on houses that hold a council licence" in note


def test_photo_leaning_to_a_licensed_house_lowers_the_finding():
    p, _ = vision_posterior_identity(_sv(mass=0.9, licensed=True), p_old=0.80, p_in_set=0.90, requirement="unlicensed")
    assert p < 0.80
    assert vision_posterior_identity(_sv(n=4), p_old=0.4, p_in_set=0.6, requirement="unlicensed") is None


def test_viewed_houses_are_rechecked_against_the_register_by_uprn():
    from landlord_radar.store import connect
    from landlord_radar.view_set import refresh_candidate_licences

    conn = connect(":memory:")
    # Filed under its operator's name, so no street or door match, but it carries the UPRN.
    conn.execute("INSERT INTO licences (council, licence_id, street_key, postcode_outward, address_raw, scheme, uprn, "
                 "snapshot_date) VALUES ('Bristol', 'L1', 'brandon trust', 'BS5', 'The Brandon Trust, 8 All Hallows Road', "
                 "'mandatory', '86155', DATE '2026-11-01')")
    sv = {"candidate_cluster": json.dumps({"n_candidates": 2, "cluster": {"doors": [8], "any_licensed": False},
          "candidates": [{"door": 8, "uprn": "86155", "street_key": "all hallows rd", "posterior": 0.7, "licensed": False},
                         {"door": 10, "uprn": "99", "street_key": "all hallows rd", "posterior": 0.3, "licensed": False}]})}
    refresh_candidate_licences(conn, sv, "BS5")
    info = json.loads(sv["candidate_cluster"])
    assert [c["licensed"] for c in info["candidates"]] == [True, False] and info["cluster"]["any_licensed"] is True
