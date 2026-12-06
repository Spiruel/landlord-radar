# landlord-radar

Cross-references UK rental adverts against public licensing registers and open
property data to surface probable regulatory breaches, with calibrated
uncertainty and a human reviewer at the end.

Status: live pipeline and static GitHub Pages frontend (`frontend/`). Data acquisition runs via the Raspberry Pi OpenRent scraper (`openrent_hmo_scraper/`), council register importers (`acquire_council_registers.py`, `sync_wdtk_registers.py`, `register_desk.py`), EPC/OS Open UPRN/PRS exemptions loaders, Street View frontage verification (`streetview.py`), and gated publication (`scripts/update_site.sh`).

```
uv sync
uv run pytest          # offline unit tests (730+ tests)
uv run python scripts/demo.py
```

## The central design claim

Two kinds of uncertainty are tracked separately and only multiplied at the end:

- `p_identity` - the posterior that the advert refers to the property we think
  it does
- `p_breach` - the posterior that the described breach is real, *given* correct
  identification

They are reported apart because they fail for different reasons and imply
different next actions. A reviewer looking at 0.4 needs to know whether to go
and confirm an address or go and read a designation notice.

This also produces the system's most useful structural insight.

### Absence beats condition breach

The obvious target - "advertised as six bedrooms, licensed for four" - is the
hard case. It needs a confident one-to-one address match, and bedrooms are a
poor proxy for permitted persons, which is what a licence actually caps.

The easy case is a listing that needs a licence on a street where **no licence
exists at all**. Address ambiguity becomes irrelevant: every candidate building
on the street is unlicensed, so the identification problem disappears and the
only residual doubt is register completeness. See `absence_posterior` in
`linkage.py`.

The middle case is a street-only listing on a street that has some licences.
That yields a base rate about the street, not evidence about a property, and
the code labels it as such (`is_street_level_only`) so it can never be
presented as an accusation. In the demo these correctly sink to the bottom of
the review queue at 0.36-0.41.

## Tiers, cheapest first

**Tier 0 - advert only, no matching.** No register join, so `p_identity` is
1.0. Prohibited payments under the Tenant Fees Act 2019, deposits above the
five-week cap (six above £50k annual rent), holding deposits above one week,
MEES breaches where the advert states an EPC band, and Renters' Rights Act 2025
checks from 1 May 2026 (children/benefits bans ss.33–34, rental bidding
s.56(3)(a), rent in advance ss.8–9 — held as `advisory` notes only so they do
not shift licensing probabilities or verdict tiers). Deterministic rules,
minimal per-listing model cost, auditable.

**Tier 1 - licensing absence.** Requires the register join and the scheme
registry. Highest legal stakes and highest value.

**Tier 2 - condition breaches.** Over-occupancy, lapsed licences. Needs a
confident match plus a register that actually published permitted occupancy,
which many do not.

**Tier 3 - cross-source contradiction.** Advertised bedrooms against EPC
habitable rooms, as an indicator of unauthorised conversion or loss of all
communal space. Weakest tier; gated heavily until Street View or EPC linkage
confirms the exact building.

## Data sources and their constraints

| Source | Use | Constraint |
|---|---|---|
| Council HMO/selective registers | Licence records | Published under Housing Act 2004 s.232 but in as many shapes as there are councils. `ingest.py` infers the column mapping and validates it against the data. |
| Energy Performance of Buildings register | UPRN, habitable rooms, band, floor area | England and Wales, updated quarterly. Non-address fields are Open Government Licence; **the address and postcode fields carry Royal Mail terms and cannot be republished.** UPRN and its coordinates are open. |
| OS Open UPRN | UPRN to coordinates | Open. This plus EPC gives address-to-UPRN linkage without an AddressBase licence. |
| PRS Exemptions Register | Defeats MEES flags | Must be checked. Unchecked MEES flags are capped at 0.65 in `check_mees`. |
| First-tier Tribunal (Property Chamber) decisions | Validation | Rent Repayment Order decisions name addresses and are adjudicated. This is the labelled positive set. |
| GLA Rogue Landlord and Agent Checker | Validation, London only | Live. Public-tier records are retained roughly 12 months in line with the Rehabilitation of Offenders Act 1974, so it is a thin and time-limited sample. A larger private tier exists but is council-only. |
| Council civil penalty and prosecution notices | Validation | Patchy, per-council, often PDF. |

Reddit and social media were considered as a validation source and rejected:
anecdote without adjudication, and no address-level ground truth. The tribunal
decisions do the same job properly.

### The keying consequence

Because EPC address strings are not republishable, anything published must be
keyed on **UPRN**, not on EPC address text. That constraint should be honoured
in the schema from day one rather than retrofitted, and `EpcRecord` documents it.

## Architecture for a public-facing tool

A public tool that asserts "this property is probably an illegal HMO" at 70%
confidence publishes an unverified allegation about an identifiable person, and
individual landlords are identifiable from an address. That is defamation
exposure on a per-flag basis, and no confidence threshold makes it safe, because
the tool would be making the assertion at scale and automatically.

The architecture that gets the public benefit without that exposure splits the
two functions:

**Public surface - restate, do not conclude.** A tenant enters an address and
sees what the public record says about it: whether a licence exists, its
permitted occupancy, its expiry, the EPC band, whether the area is under a
designation. Every line is a verbatim restatement of a public register with the
source named. No inference, no probability, no accusation. This is arguably
*more* useful to a tenant than a verdict, because a tenant holding a licence
number and an occupancy limit can bring a Rent Repayment Order claim worth up
to 24 months' rent (under the Renters' Rights Act 2025; previously 12 months).

**Private surface - the discrepancy engine.** Flags, posteriors and the review
queue stay internal, feeding referrals to councils and, where a finding is
confirmed, journalism with a right of reply. Councils hold the statutory power
to act, and a referral carries no publication risk.

If the flags must be public, the defensible version publishes aggregate
geography ("this ward has 340 licensed HMOs and an estimated 900 HMO-sized
lets") rather than per-property conclusions.

> **Current live architecture note (Dec 2026):** `frontend/` currently publishes
> calibrated `Likely Illegal` and `High Priority` alerts (and `held-back/`
> records) directly via `frontend/api/v1/` with anonymised landlord aliases and
> `sv_assets/` frontage images, plus EPC addresses/postcodes where matched.
> Moving from this research/public prototype to council production deployment
> requires restoring the strict public-vs-council split (or formal defamation /
> Royal Mail PAF / copyright / UK GDPR Art. 14 DPIA sign-off and raw-HTML/WARC
> chain-of-custody archiving via `evidence_archive.py`).

GDPR: licence holder names in registers are personal data where the landlord is
an individual. The special-purposes exemption in DPA 2018 Sch 2 Part 5 para 26
covers journalism but is not a blanket permission, and it fits the private
surface far better than the public one. Worth taking actual advice before
publishing names.

## Scraping

Two engineering principles apply when acquiring public listings:

1. **Decouple acquisition from analysis.** Ideally write raw responses to an
   immutable snapshot store first and parse from the store so evidence
   survives source changes. (`openrent_hmo_scraper` currently writes parsed
   fields to DuckDB; `evidence_archive.py` exists for hashing/archiving public
   snapshots but is not yet wired into `publish_site_from_store`.)
2. **Store extracted facts, not prose.** Republishing advert text or
   photographs on a public site carries copyright and database-right risk.
   `Listing.description` is for rule evaluation, not for display, and
   `frontend/sv_assets/` exterior crops should be restricted to an authenticated
   council/review surface in production.

## Cost

Rules over models, for the volume tier. A national listings corpus is order
10^5 to 10^6 records per month; per-listing LLM calls at that volume are
neither free nor auditable, and a regulator or a court wants to see the rule
that fired, not an embedding. Language models earn their place only on the
residue where the rules abstain - ambiguous household inference, unusual fee
wording - which should be a low single-digit percentage of volume.
`infer_households` is the natural first place to route to a model, and it
returns an explicit confidence so that abstention is detectable.

Blocking keeps the join tractable: candidate sets in the tens rather than a
cross product, so the whole pipeline runs on a laptop.

## Calibration

`WEIGHTS` in `linkage.py` are hand-set Fellegi-Sunter priors. The one thing that
must not be got wrong is documented in the code and worth repeating: **`u` must
be conditioned on the blocked population, not the national one.** Candidates
only reach the scorer if they already share a street, so postcode and street
agreement carry almost no information at that point. Setting them from national
frequencies gave two different houses on the same street a posterior of 0.27;
the test suite now pins that case under 0.05.

`calibrate()` re-estimates `m` and `u` from adjudicated reviewer decisions.
Below roughly 300 adjudicated pairs the hand-set priors are safer, because
Laplace smoothing dominates.

## Limitations and known failure modes

- **Scheme registry is still incomplete.** Additional and selective designations
  are per-council, ward-based, and expire. GeoJSON boundary polygons are now
  loaded for Nottingham and Liverpool (`data/boundaries/*.geojson`), while
  Barking & Dagenham, Waltham Forest, and Lambeth still use postcode-district
  proxies in `data/schemes.yaml` (which can misclassify near ward borders,
  e.g. Waltham Forest's three excluded wards), and most of the 22 indexed
  councils still lack `schemes.yaml` entries for local schemes.
- **Comma-less addresses lose one to two points of posterior** because the
  locality token contaminates the street key ("victoria ter leeds" against
  "victoria ter"). Measured and pinned in
  `test_same_address_different_formatting_matches`. Fixing it needs a locality
  gazetteer.
- **Bedrooms are not persons and not households.** `required_licences` returns
  nothing for a six-bedroom advert with no sharing signal, on purpose. This
  costs recall and buys precision, which is the correct trade here.
- **`s.257` HMOs cannot be established from an advert** and self-contained units
  are excluded entirely, so converted blocks of flats are invisible.
- **Documented demo baseline.** In the synthetic demo fixture, `room_count_inflation`
  fires on L001 by matching an EPC to a street-only address; demo currently
  reports precision@5 of `1.0` and full-queue precision@11 of `0.9091`
  (`L007` dropped on 6 Dec 2026 when the street base rate moved to `28%`).
- Demo fixtures are synthetic. Reported precision measures internal
  consistency, not real-world performance, and should not be quoted as if it did.

## Still to build / harden for production

- **Immutable raw-response snapshot store & wired evidence archiving:** Save raw
  OpenRent HTML/headers at scrape time and wire `evidence_archive.py` (with real
  SHA-256 hashes per register snapshot) into `publish_site_from_store()`.
- **Council outcome feedback loop (`review_outcomes.csv`) & `calibrate()`:** Only
  0 adjudicated council outcomes exist today, leaving `p_breach` hand-set.
- **Corporate ownership & planning joins:** Add Companies House officers/PSCs,
  Land Registry corporate/overseas ownership, and Article 4 direction checks on
  top of existing Splink entity resolution (`entity_resolution.py`).
- **Authenticated council referral portal:** Move unredacted alerts, case packs
  (CSV/PDF/ZIP), and advert photos behind council auth, leaving the public site
  as a pure register-fact lookup.
- **Devolved nations & full scheme coverage:** Complete GeoJSON boundaries across
  all indexed councils and add Wales (Renting Homes / Rent Smart Wales) and
  Scotland (`s.92B` registration number) rules before scraping devolved areas.
