# Privacy Notice & Data Governance (UK GDPR)

## 1. Purpose and Public Interest

Landlord Radar cross-checks publicly advertised residential lettings in England and Wales against statutory public datasets — local authority HMO licence registers, GOV.UK Energy Performance Certificates (EPCs), GOV.UK Private Rented Sector (PRS) Exemptions, OS Open UPRN, and Google Street View street-level imagery — to help local authorities, researchers, and tenants identify potentially unlicensed Houses in Multiple Occupation (HMOs) and substandard lets.

## 2. Lawful Basis & Categories of Data

* **Advert & Register Data:** Processed exclusively from public property advertisements and public statutory registers under UK GDPR Article 6(1)(f) (legitimate interests in housing compliance research and assisting local authority enforcement under the Housing Act 2004 and Renters' Rights Act 2025).
* **No Private Contact Publication:** Real agent and landlord names, phone numbers, raw advert HTML, and unconfirmed EPC addresses/postcodes are redacted or omitted from published static API files (`frontend/api/v1/`). Agents are represented publicly using deterministic pseudonymous word-pair aliases.

## 3. Safeguards Against Misidentification

1. **Street-level default:** Where an advert omits a door number, Landlord Radar checks every building on that street and never publishes an exact door number, full postcode, or door EPC certificate link unless a house number is read directly from the advert's photos or Street View confirms the building above calibrated thresholds.
2. **Temporal expiry (180-day gate):** Missing-licence findings automatically pause whenever our copy of a council's HMO register is more than 180 days old, and post-snapshot licence grant hazard is discounted continuously by council.
3. **Refutation clearing:** If Street View or an exempt/licensed record clears the suggested property without an alternative basis on the street, the listing is removed from public alerts and held back cleanly.
4. **Immutable audit trail:** Every published alert carries an SHA-256 `evidence_sha256` hash anchored in an append-only archive (`backend/data/evidence_archive/history/`) alongside scrape-time HTML SHA-256 hashes.

## 4. Right of Reply, Licence Updates & Erasure Requests

Landlords, managing agents, and local housing officers can submit a licence reference, exemption reference, "duly made" pending application reference, or factual correction directly from any listing on the site via **Landlord or agent? Report a licence or correction** under *Tenant Rights & Report to Council*. Verified licences or exemptions update the record cleanly and clear affected alerts on rebuild.
