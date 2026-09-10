# CLAUDE.md

Context for agents working in this repository. Read `README.md` for the full
design rationale; this file is the short version plus the rules that are easy
to break without noticing.

## What this is

A local pipeline that cross-references UK rental adverts against public
licensing registers and open property data to surface probable regulatory
breaches, with calibrated uncertainty and a human reviewer at the end. It runs
locally. Nothing is published.

## Commands

```
uv sync
uv run pytest                    # must stay green
uv run python scripts/demo.py    # end-to-end on synthetic fixtures
```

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
   trades recall for precision on purpose.

4. **Every flag carries a statute.** A flag without a citation is not
   actionable. `Flag.statute` is not optional in practice.

5. **Never assert absence of a licence past the register snapshot date.**
   `snapshot_date` is a hard gate in `linkage.absence_posterior` (the `stale`
   check), not a probability adjustment. `register_completeness` still caps
   confidence for export omissions; it does not cover staleness.

6. **Prefer rules to models for the volume tier.** A regulator wants to see the
   rule that fired. Models belong only on the residue where rules abstain, and
   `infer_households` returns an explicit confidence so abstention is
   detectable.

7. **No network access in tests.** Fixtures are synthetic and inline. Any
   acquisition code must be separable and must write to a snapshot store that
   parsing reads from, so the corpus survives a source starting to block.

8. **British English in code comments, docstrings and prose.** Existing code
   uses `normalise`, `licence`, `analyse`.

## Known limitations, already documented

Do not "fix" these silently or treat them as bugs without reading the README
section on them: comma-less addresses losing one to two points of posterior
via locality contamination of the street key; `s.257` HMOs being invisible;
self-contained units being excluded entirely; the postcode-district proxy for
ward-based designations in `data/schemes.yaml`; and the deliberate
`room_count_inflation` false positive in the demo, which accounts for the
precision@12 of 0.75.

## Done

- **Register snapshot dates.** `snapshot_date` flows through the register
  load (`ingest.py`, `data/registers_manifest.yaml`) and gates absence
  assertions as a hard cutoff in `linkage.absence_posterior` (see invariant 5).
  `register_completeness=0.97` still stands for export omissions specifically;
  it is no longer doing staleness's job too.
- **Statutory defences.** `exemptions.py` models PRS Exemptions Register
  entries (duly made applications, temporary exemption notices) and defeats
  flags in `triage.py`/`store.py` when a property is presumed covered.
- **Council resolution.** `councils.py` resolves postcode to local authority
  (ONS Postcode Directory via postcodes.io, outward-code fallback) and feeds
  `store.py`'s `council` lookup. Ward geometry for designations is still the
  postcode-district proxy noted under known limitations.

## Backlog, in priority order

1. **Listing deduplication and observation history.** The same property appears
   across portals, agents and repeated relistings. Without a property-candidate
   entity, precision@k is measuring one property counted many times. The
   history is also evidence in its own right.
2. **Landlord-level entity resolution.** Cluster on agent, phone and licence
   holder; join to Companies House officers and PSCs and to Land Registry
   corporate and overseas ownership data. The landlord is the unit of
   enforcement, not the property.
3. **Floorplan extraction.** Room count and room area directly, checked against
   the minimum sleeping-room sizes in the 2018 mandatory conditions
   regulations. Run on the flagged residue only, for cost.
4. **Scotland.** Adverts must carry the landlord registration number or the
   phrase "landlord registration pending" under s.92B of the Antisocial
   Behaviour etc. (Scotland) Act 2004. That is a text-only detection needing no
   address matching, against a single national register, with an HMO threshold
   of three rather than five. Better data than anywhere in England.
5. **Validation harness.** First-tier Tribunal (Property Chamber) Rent
   Repayment Order decisions as adjudicated positives. Plus aggregate
   plausibility checks (`scripts/validate_plausibility.py` has a first pass):
   licensed HMO count against estimated HMO stock per council will reveal a
   precision problem without adjudicating anything.
6. **Review loop.** Capture rejection *reasons*, not just accept/reject, so
   false positives can be attributed to stale register versus address parse
   versus household inference. `calibrate()` needs this input to be worth
   running.
7. **Photo-to-Street-View cross-check.** A real case this session (Ferndale
   Avenue, E17) showed a confident (p=0.90) geo-match land on the wrong
   building because OpenRent's own map pin was ~58m off the true address -
   the pin was 5m from the matched building and correct by every measure
   available to this pipeline, so no code bug was involved. Comparing a
   listing's own photos against Street View imagery for the matched
   address (and any close blind-spot candidate) is the most promising way
   to catch this class of error, but is a genuinely new kind of capability
   for this project: it needs listing photos (not currently scraped),
   Street View imagery (Google Maps Platform, not a free UK government
   source like everything else this pipeline depends on), and either a
   human reviewer glancing at both or an actual image-similarity model
   (this project has had zero ML dependencies so far - invariant 6).
   Deliberately not started - flagged here as a real option, not a plan.

## Style

Small, tested commits. When you change matching behaviour, report the effect on
the demo's precision@5 and precision@12 in the commit message. Document
negative results rather than deleting the experiment.
