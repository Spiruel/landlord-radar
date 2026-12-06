# Statistical & Verification Methodology

## 1. Core Design Principle: Identity vs. Breach Separation

Every statutory finding decomposes overall certainty into three explicit factors:

$$P(\text{joint}) = P(\text{identity}) \times P(\text{breach}) \times F_{\text{freshness}}$$

* **$P(\text{identity})$:** Probability that the advertised property maps to a specific non-compliant address (or that all compatible homes on an unambiguously matched street fail the same criterion).
* **$P(\text{breach})$:** Probability that the rule is breached conditional on the address being identified (accounting for room/sharer heuristics, selective vs. Part 2 HMO scheme rules, register completeness against MHCLG LAHS returns, temporal continuity, and address-matching miss rates).
* **$F_{\text{freshness}}$:** Continuous temporal survival probability (`still_unlicensed`) pricing expected licence grants between the register effective issue date and advert observation or future tenancy start date; hard-pauses to `0.0` once snapshot age exceeds 180 days or effective date age exceeds 365 days.

A finding on identity never alters $P(\text{breach})$, and advert-text severity never inflates $P(\text{identity})$.

## 2. Address Resolution & Empirical Identity Caps

1. **Street-only adverts (`street_identity.py`):** When an advert hides its door number, Landlord Radar restricts to verified EPC streets in the advert's outward postcode where any map pin is within 150 m (`pin_agrees`).
   * If zero buildings hold a covering licence (`stronger_match`), all buildings fail the same criterion regardless of door.
   * On mixed streets (`weaker_match`), compatible homes are weighted using a fitted likelihood ratio $r$ (`fitted_r()`, lower 95% confidence bound) reflecting that licensed HMOs account for a disproportionate share of shared room lets. Public identity for licence findings on mixed streets is capped at `NATIONAL_UNLICENSED_SHARE` (`0.28`).
2. **Selective licences:** A property holding only a Part 3 Selective Licence does not clear a Part 2 Mandatory HMO (5+ sharers) or Additional HMO check.
3. **Empirically fitted identity ceilings (`fit_identity.py` & `identity_fit.py`):**
   * The `licence` identity cap is fitted on human-labelled adverts (`real_advert_labels.jsonl` verified matches where advert street matches the true building street in EPC records) and uses the **lower 95% Wilson confidence bound** for point estimates `p_calibrated` alongside the full 95% interval `p_calibrated_ci95`.
   * The `confirmed_zero_licence` subset is tracked as an orthogonal diagnostic verifying confirmed-door register negatives.
4. **Frontage Verification (`streetview.py` + `vision_calibration/`):**
   * Exterior advert photos are compared against candidate house Street View imagery using CLIP + DINOv2 + homography-filtered local patches and optional door-number OCR.
   * Multi-house terrace runs (`view_set` and `candidate_cluster`) weight licensed neighbours by fitted `r` and update via the exact Law of Total Probability (`_view_set_posterior`) bounded by street confidence. Refuted wrong-door matches (`refuted_wrong_uprn`) block candidate resurrection and zero out door-scoped findings.

## 3. Tiering & Credible Intervals

* **Likely Illegal:** Active statutory house/licence finding with $P(\text{joint}) \ge 0.50$, and either Street View door confirmation or a `stronger_match` street where no building could make the let legal.
* **High Priority:** Active statutory finding with $P(\text{joint}) > 0.28$ (above the MHCLG national unlicensed baseline), or corroborating multi-finding evidence on a confirmed home.
* **Credible Intervals (`p_joint_ci95`, `p_calibrated_ci95`):** Emitted from the Wilson upper/lower bounds on fitted identity parameters.
* **De-duplicated Advisory Signals:** Discriminatory `"No DSS"` wording (`Renters' Rights Act 2025`) and the out-of-fold `shadow_model` score never trigger public alerts on their own when standard checks already classify a property cleanly.

## 4. Scientific Validation & Strict Publishing Gates

Before any site data reaches `frontend/api/v1/`, both strict scripts must exit `0`:

1. **`run_placebos.py --strict`:** Sends innocent-by-construction synthetic adverts matching real OpenRent formatting through `triage`, `calibration`, and `sanitise_public_payload` across licensed streets, licensed doors, whole-family lets, selective lets, resident-landlord lodgers, MEES-compliant homes on F/G streets, multi-room ads from one licensed HMO, stale-register adverts, 1–2 bed flats, and uncovered councils, alongside positive unlicensed controls. Requires 0% published placebo rate, Wilson 95% CI upper bound $\le 16\%$ ($n \ge 20$), all core classes tested, and positive detection power $\ge 50\%$.
2. **`run_audits.py --strict`:** Checks licensed-address miss rates, permutation placebos (within-district), within-council register lag trends, register street reachability ($\ge 90\%$) and district UPRN consistency ($\ge 98\%$), council scheme expiry (`schemes.yaml`), and `public_summary` metrics rendered into `frontend/audits.json`.
3. **`check_public_hygiene.py`:** Enforces zero tracked raw `backend/docs/` files in git, zero un-sanitised keys/EPC door leaks, intact `sv_assets/` references, valid SHA-256 archive hashes, and `failures == 0`.
