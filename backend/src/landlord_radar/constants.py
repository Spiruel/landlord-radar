"""Numbers several modules must agree on, defined once.

Each one is quoted on the public site too; change it here and the site text that
renders it follows.
"""

from __future__ import annotations

# Share of England's mandatory-licensable HMOs without a licence. MHCLG Local
# Authority Housing Statistics 2024-25, section F: 132,246 estimated licensable (f9a)
# against 95,217 licensed (f10a), so 37,029 or 28.0%. data/lahs/ holds the workbook.
LAHS_YEAR = "2024-25"
LAHS_LICENSABLE = 132_246
LAHS_LICENSED = 95_217
NATIONAL_UNLICENSED_SHARE = round((LAHS_LICENSABLE - LAHS_LICENSED) / LAHS_LICENSABLE, 2)

# A register copy older than this pauses every "no licence" finding that rests on it
# (CLAUDE.md invariant 5 is the per-listing snapshot gate; this is the register-wide
# pause).
REGISTER_MAX_AGE_DAYS = 180
# The licences in a copy run only to its fitted effective date (register_staleness); data
# older than this is too stale to price by a hazard rate, whatever the download date.
REGISTER_MAX_EFFECTIVE_AGE_DAYS = 365

# A postcode district is put in one council only when at least this share of its
# postcodes lie in that council.
DISTRICT_COUNCIL_MAJORITY = 0.97


def p_unlicensed_given_not_found(completeness: float, prior: float = NATIONAL_UNLICENSED_SHARE) -> float:
    """Chance a licensable home is unlicensed, given our register copy has no licence
    for it and holds `completeness` of the council's licences.

    Bayes: prior / (prior + (1 - prior) * (1 - completeness)). A licensed home is
    missing from our copy with probability (1 - completeness); an unlicensed one is
    missing for certain. With the national prior of 28%, a copy holding 97% of
    licences leaves about 93% confidence and one holding 80% leaves about 66%.
    """
    c = min(1.0, max(0.0, float(completeness)))
    den = prior + (1.0 - prior) * (1.0 - c)
    return 1.0 if den <= 0 else prior / den
