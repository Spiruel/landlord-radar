# landlord-radar

Cross-references UK rental adverts against public licensing registers and open
property data to surface probable regulatory breaches, with calibrated
uncertainty and a human reviewer at the end.

Status: working skeleton with a tested matching core. Data acquisition is not
implemented and must run outside this repository's sandbox.

```
uv sync
uv run pytest          # 34 tests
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
blanket source-of-income exclusions, and MEES breaches where the advert states
an EPC band. Deterministic rules, no per-listing model cost, fully auditable.
Build this first: it is nearly free and immediately actionable.

**Tier 1 - licensing absence.** Requires the register join and the scheme
registry. Highest legal stakes and highest value.

**Tier 2 - condition breaches.** Over-occupancy, lapsed licences. Needs a
confident match plus a register that actually published permitted occupancy,
which many do not.

**Tier 3 - cross-source contradiction.** Advertised bedrooms against EPC
habitable rooms, as an indicator of unauthorised conversion or loss of all
communal space. Weakest tier; the demo contains a deliberate false positive
here (see Limitations).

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
to twelve months' rent.

**Private surface - the discrepancy engine.** Flags, posteriors and the review
queue stay internal, feeding referrals to councils and, where a finding is
confirmed, journalism with a right of reply. Councils hold the statutory power
to act, and a referral carries no publication risk.

If the flags must be public, the defensible version publishes aggregate
geography ("this ward has 340 licensed HMOs and an estimated 900 HMO-sized
lets") rather than per-property conclusions.

GDPR: licence holder names in registers are personal data where the landlord is
an individual. The special-purposes exemption in DPA 2018 Sch 2 Part 5 para 26
covers journalism but is not a blanket permission, and it fits the private
surface far better than the public one. Worth taking actual advice before
publishing names.

## Scraping

You have accepted the terms-of-service risk, so this is engineering rather than
advice. Two practical consequences:

1. **Decouple acquisition from analysis.** Write raw responses to an immutable
   snapshot store first and parse from the store. When a source starts blocking,
   the corpus survives. Nothing in this repository does any fetching.
2. **Store extracted facts, not prose.** Republishing advert text or photographs
   on a public site is a copyright and database-right problem distinct from the
   scraping itself, and it is the one most likely to produce a takedown.
   `Listing.description` is for rule evaluation, not for display.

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

- **Scheme registry is the weak point.** Additional and selective designations
  are per-council, ward-based, and expire. `data/schemes.yaml` uses postcode
  districts as a proxy for wards and will misclassify at boundaries. The proper
  fix is point-in-polygon against ward geometry using UPRN coordinates.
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
- **Documented false positive.** In the demo, `room_count_inflation` fires on
  L001 at 0.67 by matching an EPC to a street-only address. Tier 3 needs a
  confident UPRN before it should be trusted. Demo precision@12 of 0.75 is
  entirely accounted for by that flag plus the two correctly-demoted
  street-level base rates; precision@5 is 1.0.
- Demo fixtures are synthetic. Reported precision measures internal
  consistency, not real-world performance, and should not be quoted as if it did.

## Not built yet

Acquisition and snapshot store; EPC and OS Open UPRN loaders; ward-boundary
geography; the tribunal-decision validation harness; agent and phone-number
clustering for rent-to-rent chains; Article 4 direction cross-reference; the
public address-lookup surface.
