# CLAUDE.md

Context for agents working in this repository. Read `README.md` for the full
design rationale; this file is the short version plus the rules that are easy
to break without noticing.

## What this is

A pipeline that cross-references UK rental adverts against public licensing
registers and open property data to surface probable regulatory breaches, with
calibrated uncertainty and a human reviewer at the end. It runs locally and
exports a static API (`frontend/api/v1/`) and public UI (`frontend/`) to GitHub
Pages from `master` via `scripts/update_site.sh`.

## Commands

```
uv sync
uv run pytest                    # must stay green
uv run python scripts/demo.py    # end-to-end on synthetic fixtures
uv run python scripts/run_audits.py --strict   # after every pipeline run, before publishing
uv run python scripts/run_placebos.py --strict # end-to-end placebo adverts, before publishing
```

`run_placebos.py` feeds adverts that are innocent by construction (licensed houses
advertised within their licence, by street and with the number, let by room and whole;
1-2 bed flats outside selective schemes; selective lets; single-family 5-bed lets;
resident-landlord lodgers; Band C homes on Band F/G streets; multi-room ads for one
licensed HMO; large lets in councils whose register we don't hold) to the real
`run_openrent_pipeline.py` (`--reuse-registers`) on a CoW copy of the store, then exports,
calibrates and sanitises the copy exactly as the site is. --strict fails if any placebo
is published or accused, if named licensed doors miss their licence >2%, or if numbered/street-only
positive controls fail detection power thresholds. `tests/test_placebos.py` is the synthetic
version (every gate there has a positive control too, including that publication is
reachable at all). A placebo may keep the prior (a street-only advert on a street with
licences could be any house there) but never more than `NATIONAL_UNLICENSED_SHARE`.

Routine update (Pi scrape -> live site), on master:

```
scripts/update_site.sh            # pull from pi, pipeline, staleness/identity fits, Street View, audits --strict, placebos --strict, commit, push
scripts/update_site.sh --help     # --no-pull, --no-vision, --no-push, --registers (monthly)
```

GitHub Pages deploys `frontend/` from master only; data committed on a side branch never
reaches the site. The site reads its data through `frontend/api.js` from a static API in
`frontend/api/v1/` (`site_api.py`: index, alerts, a lean held-back list, one file per held-back
property, registers one postcode district at a time); the whole public payload is
`backend/docs/public.json`, which audits and scripts read and which is not served. Publishing prunes `sv_assets` images that no published data refers to
(`sv_assets.prune_unreferenced_assets`). Pi-side ops (push code, cron, status) are
`scripts/sync_pi.sh`; manual register triage/ingestion is handled by `register_desk.py` (`scripts/register_desk.py` + browser extension in `frontend/tools/register-collector/`). `evidence_archive.py` archives SHA-256 receipts during `publish_site_from_store()`, `shadow_model.py` scores internal leads (and never triggers public alerts when standard checks already classify a property), and `run_openrent_pipeline.py` supports `--reuse-registers` and smart EPC postcode-cache skipping to keep routine updates fast.

`run_audits.py` (landlord_radar/audits.py) writes data/audits/audit-<date>.json. With
--strict it fails on: a negative control firing (a mandatory finding on a 1-2 bed let,
a "no licence" finding on a licence-matched home), a register whose streets mostly
aren't in the EPC gazetteer or whose UPRN links leave its district, licensed houses
written advert-style failing to find their licence (>2%; awkward EPC spellings are tested
too but reported apart), a council with >60% of large lets strongly flagged, or a
published share above the national unlicensed share (`constants.NATIONAL_UNLICENSED_SHARE`,
LAHS 2024-25, 28%), taken over the large lets our rules say need a mandatory licence. The
landlord placebo (flags shuffled within council / district x size / street x size) is
reported, not gated, with its power (`power.powered`: street x size has almost no strata
holding two landlords, so its "no effect" means nothing); its verdict is written from the
data. Read it before claiming anything about repeat landlords. Also gated: harmless
rewrites of a licensed house's address (>2% turn into "no licence" against the same
address as written; all verdict changes are reported) and of advert text (>2% change
their licence requirement). Also gated: the shuffled-register placebo (large lets must sit on
licensed streets more often than on random same-size streets in the district, and more so
than 1-2 bed lets). Reported only: register-loss stress (how often a
licensed house missing from our register copy is called unlicensed, one licence at a time and
with others missing too), same-home consistency across adverts (all three outcomes, read on the
strong licence finding), flag rates by rent quintile within council x size (fairness), the landlord
test's own calibration on made-up landlord-blind flags, the raw "no licence on this street" signal (not the
date-gated finding) by how long after the register copy the advert was seen, and flag rates against each council's register
completeness, negative controls with nothing to test said so, and reliability (predicted against observed: p_identity against Street View photo
checks, right meaning the house Street View found is unlicensed for a licence finding and is the same house for a house finding, p_breach against reviewer outcomes in data/review_outcomes.csv once there are any). It also writes frontend/audits.json, the plain-words cards on the About page.

## Invariants

These are load-bearing. Changing any of them requires a corresponding test
change and an explicit note in the commit message.

1. **`p_identity` and `p_breach` stay separate.** They fail for different
   reasons and imply different reviewer actions. Only multiply at the point of
   ranking, in `Flag.p_joint`. Do not introduce a single blended confidence.

2. **`u` values in `linkage.WEIGHTS` are conditioned on the blocked
   population, not the national one.** Candidates only reach the scorer if they
   already share a street, so postcode and street agreement carry almost no
   information at that point. An earlier version set these from national
   frequencies and gave two different houses on the same street a posterior of
   0.27. `test_different_number_same_street_does_not_match` pins this. If you
   retune, re-run that test and the demo before believing the result.

3. **Bedrooms are not persons and are not households.** Licences cap persons.
   `required_licences` deliberately returns nothing for an advert with no
   sharing signal, and `check_over_occupancy` applies a margin when occupancy
   was inferred from bedroom count rather than an explicit tenant cap. This
   trades recall for precision on purpose. A room let's bedrooms do count as
   its occupants once let: the advertised room is empty when seen, but the
   finding is about the home as the advert means to fill it (a 5-bed room let
   needs a mandatory licence). Registers agree: where a council's room count
   is bedrooms (Birmingham), 92% of licences permit exactly that many people.
   (A one-person vacancy margin was tried on 5 Dec 2026 and reverted.)

4. **Every flag carries a statute.** A flag without a citation is not
   actionable. `Flag.statute` is not optional in practice.

5. **Never assert absence of a licence past the register snapshot date
   without pricing how stale it is.** `snapshot_date` is still a hard gate in
   `linkage.absence_posterior` (the `stale` check) for triage's first pass. The
   second pass (`triage.second_pass_stale_flags`) surfaces those findings
   provisionally, and calibration prices them, and every other "no licence"
   finding, with `register_staleness.still_unlicensed`: the chance a home
   unlicensed at the copy's effective date is still unlicensed when the advert
   was first seen, exp(-h x months), with each council's export lag and grant
   hazard h fitted from its own issue dates (`scripts/fit_register_staleness.py`
   -> `data/register_staleness_fit.json`, refit by `update_site.sh`). A register
   over 180 days old is still paused outright. `register_completeness` caps
   confidence for export omissions; it does not cover staleness. (Changed
   5 Dec 2026 at the owner's direction: before, provisional findings took a
   flat x0.85.)

6. **Prefer rules to models for the volume tier.** A regulator wants to see the
   rule that fired. Models belong only on the residue where rules abstain, and
   `infer_households` returns an explicit confidence so abstention is
   detectable.

7. **No network access in tests.** Fixtures are synthetic and inline. Any
   acquisition code must be separable and must write to a snapshot store that
   parsing reads from, so the corpus survives a source starting to block.

8. **British English in code comments, docstrings and prose.** Existing code
   uses `normalise`, `licence`, `analyse`.

9. **The map pin directs the search; it never decides.** An OpenRent pin isn't
   necessarily where the home is. It may order where Street View looks first, and
   it may hold a claim back (`address_checks.pin_agrees`: no street-wide claim when
   the pin is over 150 m from the named street), but it must never choose the house
   a finding is about, raise an identity, pick the council, or repair a street name.
   The same goes for the camera ray from the advert's own Street View view: an
   address, door or EPC from it counts only after a photo or house-number match
   confirms it (`status == "confirmed_match"`). The pin -> nearest building route
   (`uprn.geo_match_epc`) is not passed to triage for this reason.

## Known limitations, already documented

Do not "fix" these silently or treat them as bugs without reading the README
section on them: comma-less addresses losing one to two points of posterior
via locality contamination of the street key; `s.257` HMOs being invisible;
self-contained units being excluded entirely; GeoJSON ward boundaries live only
for Nottingham and Liverpool (`data/boundaries/*.geojson`) while Barking &
Dagenham, Waltham Forest and Lambeth still rely on postcode-district proxies
in `data/schemes.yaml` (and most indexed councils lack local scheme entries);
and the deliberate `room_count_inflation` false positive in the demo, which accounts for the
precision@11 (the full queue - `demo.py` reports it against `len(queue)`,
not a fixed number, so this label tracks whatever the fixture set currently
produces) of 0.9091 (13 / 0.7692 until 6 Dec 2026, when the street base rate
became the measured national 28% rather than a hand-set 45%, dropping L007). Re-run `uv run python scripts/demo.py` after touching
the fixtures or the matching logic and update this figure rather than
leaving it stale - it had drifted from an earlier precision@12/0.75 before
this note.

## Done

- **Register snapshot dates.** `snapshot_date` flows through the register
  load (`ingest.py`, `data/registers_manifest.yaml`) and gates absence
  assertions as a hard cutoff in `linkage.absence_posterior` (see invariant 5).
  Export omissions are applied once, in calibration, from each register's measured
  completeness by Bayes against the national unlicensed share
  (`constants.p_unlicensed_given_not_found`); `linkage.absence_posterior` no longer
  carries a flat 0.97 (it counted omissions twice, and in the wrong form).
- **Statutory defences.** `exemptions.py` models PRS Exemptions Register
  entries (duly made applications, temporary exemption notices) and defeats
  flags in `triage.py`/`store.py` when a property is presumed covered.
- **Council resolution.** `councils.py` resolves postcode to local authority
  (ONS Postcode Directory via postcodes.io, outward-code fallback) and feeds
  `store.py`'s `council` lookup. GeoJSON boundary polygons are live for
  Nottingham and Liverpool (`data/boundaries/*.geojson`), while remaining
  designations in `data/schemes.yaml` use the postcode-district proxy noted
  under known limitations.
- **Landlord-level entity resolution (partial).** `entity_resolution.py` (Splink 4)
  clusters adverts on agent, phone, and licence holder; corporate/overseas
  ownership joins (Companies House, Land Registry) remain in the backlog.
- **Photo-to-Street-View frontage & door-number verification.** `streetview.py`,
  `frontage_model.py`, `similarity_map.py`, `door_numbers.py`, `view_set.py`, and
  `scripts/run_vision_batch.py` fetch OpenRent gallery photos and Street View
  imagery (CLIP exterior classifier + DINOv2/Lab/HOG/ORB frontage matching +
  OCR door numbers + street sweeps), fitted into `data/identity_fit.json` via
  `identity_fit.py` / `scripts/fit_identity.py`.
- **Listing deduplication and observation history.** `triage.
  property_candidate_key` (SQL equivalent: `store._PROPERTY_CANDIDATE_KEY_SQL`,
  kept in sync via a cross-consistency test) groups listings on
  (postcode_outward, street_key, agent, bedrooms, property_type) into one
  property candidate - concurrent room-ads for one shared house and
  relistings months apart both collapse to one row. `property_rollup` now
  groups by this id (`n_listing_ids`, `urls`, `first_seen`/`last_seen`
  span the full merged observation history); `review_queue` carries the id
  as context without changing its per-flag grain. Landlord-level entity
  resolution (below) is the next layer up - this only collapses ads for
  the same property, not a landlord's distinct properties.

- **Street-only adverts (which house is it?).** `street_identity.py` is the one
  definition, with the scenarios in its docstring. If no home on the street could make
  the let legal, confidence is the street's, not the street's length. If some could, a
  weighted mixture is used: a licensed home counts r times an unlicensed home that could
  hold the let. r is fitted from adverts whose house is known
  (`scripts/fit_street_identity.py` -> `data/street_identity_fit.json`), using the upper
  end of its 95% interval. Separate lets by different landlords, live at the same time,
  can't all sit in the K legal homes, so each is capped at K / M (`street_lets`). A
  licence holder with the advertiser's name weights that home up (`R_HOLDER_MATCH`,
  hand-set). With any home on the street that could make the let legal, the mixture
  is capped at `NATIONAL_UNLICENSED_SHARE` (6 Dec 2026: the end-to-end placebos found a
  licensed house's own street-only advert at 0.54, high priority, on a 150-home street;
  the fitted r treats every home as a candidate HMO). The export records the identity before the sweep (`street_sweep.p_street`)
  so calibration applies the sweep once; it was applied twice before 5 Dec 2026. The
  rule for which homes could make a let legal is `street_identity.street_alternatives`
  (one house clearing any one finding counts); the old triage copies are gone. Any
  council licence counts, a selective one included for an HMO finding (6 Dec 2026: a
  sharer let in a selectively licensed home holds the wrong licence, not none, and that is
  for the council; before, 18 alerts, 15 in Nottingham, were on streets whose only
  licences were selective). The over-licence check still reads only HMO licences. The fit
  uses the same plausible homes as the model and reports r without the Street View
  cases too. Numbers the site quotes come from `street_identity.public_fit` via
  `method_numbers` in the payload, not from copies in the text.
  Re-run the fit after a large Street View or door-number batch.

## Backlog, in priority order

1. **Corporate landlord & planning joins.** Extend `entity_resolution.py`
   (already clustering agent, phone and licence holder) with Companies House
   officers/PSCs, Land Registry corporate/overseas ownership, and Article 4
   directions. The landlord is the unit of enforcement, not the property.
2. **Floorplan extraction.** Room count and room area directly, checked against
   the minimum sleeping-room sizes in the 2018 mandatory conditions
   regulations. Run on the flagged residue only, for cost.
3. **Wales & Scotland.** Gate devolved jurisdictions cleanly in `text_rules.py`
   and `licensing.py`: Rent Smart Wales + Renting Homes (Wales) Act 2016 before
   ingesting Welsh districts, and Scotland landlord registration (`s.92B`
   Antisocial Behaviour etc. (Scotland) Act 2004, HMO threshold 3).
4. **Validation harness wiring & ground truth.** `ftt_validation.py` (FTT RRO
   decisions) and `scripts/validate_plausibility.py` exist, but are not yet
   wired into `run_audits.py` or `update_site.sh`. Expand verified
   `identity_fit` and FTT evaluation sets.
5. **Review loop & chain of custody.** Capture council/reviewer rejection
   *reasons* in `data/review_outcomes.csv` so `calibrate()` can fit empirical
   `p_breach`, wire `evidence_archive.py` into `publish_site_from_store()`, and
   capture raw advert HTML/WARC snapshots at scrape time.

## Style

Small, tested commits. When you change matching behaviour, report the effect on
the demo's precision@5 and precision@(full queue) in the commit message -
`uv run python scripts/demo.py` prints both, the second always against
`len(queue)` for whatever the current fixture set produces (11 as of this
writing - see "Known limitations"), not a number to hardcode here. Document
negative results rather than deleting the experiment.
