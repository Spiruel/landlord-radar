"""Canonical models.

Every source is coerced into these shapes at ingest so that the matching and
rules layers never touch source-specific field names. Sources differ wildly:
one council publishes "Max no. of persons", another "Total occupancy permitted",
another only a bedroom count. That mess is confined to :mod:`ingest`.
"""

from __future__ import annotations

import datetime as dt
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from .normalise import CanonAddress


class SchemeType(StrEnum):
    """Licensing regimes. Getting these wrong is the single largest source of
    false positives, because thresholds differ by council and by date."""

    MANDATORY = "mandatory"      # England-wide: 5+ occupants, 2+ households
    ADDITIONAL = "additional"    # Council-designated: typically 3-4 occupants
    SELECTIVE = "selective"      # All private lets in a designated area
    S257 = "s257"                # Converted blocks of flats
    UNKNOWN = "unknown"


class Tenure(StrEnum):
    WHOLE_PROPERTY = "whole_property"
    ROOM_ONLY = "room_only"
    STUDIO = "studio"
    UNKNOWN = "unknown"


class Licence(BaseModel):
    """One licence record from a council register."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    licence_id: str
    council: str
    address: CanonAddress
    scheme: SchemeType = SchemeType.UNKNOWN
    max_persons: int | None = None
    max_households: int | None = None
    licensed_rooms: int | None = None
    issued: dt.date | None = None
    expires: dt.date | None = None
    licence_holder: str | None = None
    status: str | None = None
    source_row: dict[str, str] = Field(default_factory=dict)

    def active_on(self, when: dt.date) -> bool | None:
        """``None`` means the register did not tell us. Treating unknown dates
        as active is a precision trap; callers must handle the None."""
        if self.expires is None and self.issued is None:
            return None
        if self.expires is not None and when > self.expires:
            return False
        if self.issued is not None and when < self.issued:
            return False
        return True


class Listing(BaseModel):
    """One rental advert."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    listing_id: str
    source: str
    address: CanonAddress
    seen: dt.date
    bedrooms: int | None = None
    max_tenants: int | None = None
    tenure: Tenure = Tenure.UNKNOWN
    rent_pcm: float | None = None
    deposit: float | None = None
    property_type: str | None = None
    epc_band: str | None = None
    description: str = ""
    agent: str | None = None
    agent_phone: str | None = None
    url: str | None = None
    # A per-listing advertiser-contact id, when the source exposes one
    # (e.g. OpenRent's /messagelandlord/<id>). NOT a persistent per-
    # landlord identity, despite looking like one: verified against real
    # scraped data, it is numerically identical to the listing's own URL
    # id on every row checked (OpenRent's messagelandlord route is per-
    # property, not per-account) - see openrent_hmo_scraper/parser.py's
    # _get_landlord_id docstring for the full finding. triage.
    # _dedup_same_property and store.flagged_landlord_concentration both
    # key on `agent` (the display name) instead, not this field - kept
    # here only as a per-listing reference id.
    landlord_id: str | None = None
    # Coordinates from the listing's embedded map, when the source exposes
    # them (e.g. OpenRent's data-lat/data-lng attributes) - present even on
    # adverts that withhold the street number, which is the whole reason
    # to capture them: this is the one path back to real building-level
    # identification (via a UPRN gazetteer) for a source where 0/2062 real
    # listings carried a house number this session. Not resolved to
    # anything yet - see openrent_hmo_scraper/parser.py's _get_lat_lng
    # docstring for what's still blocked (an OS Open UPRN download) and
    # why nothing here guesses at a schema for a dataset not yet obtained.
    lat: float | None = None
    lng: float | None = None
    # address_checks: distance from the map pin to the nearest home on the advert's street
    # (None when either is unknown), and the advert's own street key when it was a
    # misspelling repaired to a real street near the pin.
    street_pin_m: float | None = None
    street_repaired_from: str | None = None
    raw_html_sha256: str | None = None

    @property
    def implied_occupants(self) -> int | None:
        """Occupants implied by the advert.

        Bedrooms are not occupants and the distinction matters legally, so we
        take the advertised tenant cap where given and otherwise treat one
        bedroom as one occupant. That is a floor, not an estimate: doubles in
        student lets routinely take two, which biases us towards under-counting
        and therefore towards false negatives rather than false positives.
        """
        if self.max_tenants is not None:
            return self.max_tenants
        return self.bedrooms


class EpcRecord(BaseModel):
    """A row from the Energy Performance of Buildings register.

    Note the licensing asymmetry: the non-address fields are Open Government
    Licence, but ADDRESS1-3 and POSTCODE carry Royal Mail terms. UPRN and its
    coordinates are open. Anything published must therefore be keyed on UPRN,
    not on the EPC address strings.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    lmk_key: str
    uprn: str | None = None
    address: CanonAddress
    current_band: str | None = None
    habitable_rooms: int | None = None
    total_floor_area: float | None = None
    property_type: str | None = None
    built_form: str | None = None
    lodgement_date: dt.date | None = None
    tenure: str | None = None


class Severity(StrEnum):
    INFO = "info"
    REVIEW = "review"
    STRONG = "strong"


class FlagKind(StrEnum):
    NO_LICENCE_MANDATORY = "no_licence_mandatory"
    NO_LICENCE_ADDITIONAL = "no_licence_additional"
    NO_LICENCE_SELECTIVE = "no_licence_selective"
    OVER_OCCUPANCY = "over_occupancy"
    LAPSED_LICENCE = "lapsed_licence"
    MEES_BREACH = "mees_breach"
    NO_EPC = "no_epc"
    PROHIBITED_FEE = "prohibited_fee"
    EXCESSIVE_DEPOSIT = "excessive_deposit"
    EXCESSIVE_HOLDING_DEPOSIT = "excessive_holding_deposit"
    DISCRIMINATORY_TERMS = "discriminatory_terms"
    RENTAL_BIDDING = "rental_bidding"
    RENT_IN_ADVANCE = "rent_in_advance"
    ROOM_COUNT_INFLATION = "room_count_inflation"
    UNDERSIZED_ROOM_INDICATOR = "undersized_room_indicator"
    SHADOW_HMO_INDICATOR = "shadow_hmo_indicator"


class Flag(BaseModel):
    """A candidate breach, always carrying its own uncertainty.

    ``p_breach`` is the posterior that the described breach is real *given* the
    identification is correct. ``p_identity`` is the posterior that the listing
    refers to the property we think it does. They are reported separately
    because they fail for different reasons and a reviewer needs to see which
    one is weak.
    """

    listing_id: str
    kind: FlagKind
    p_identity: float = 1.0
    p_breach: float = 1.0
    severity: Severity = Severity.REVIEW
    evidence: list[str] = Field(default_factory=list)
    statute: str | None = None
    matched_licence_id: str | None = None
    needs_human: bool = True
    # Set only by triage.second_pass_stale_flags: an absence flag the first
    # pass would have suppressed under the CLAUDE.md invariant 5 hard gate
    # (register snapshot older than the listing), produced anyway under an
    # explicit "assume the register is still accurate" assumption, at a
    # discounted confidence. Never set True by triage_listing itself - the
    # first pass's gate is unchanged. A reviewer or query filtering on this
    # field is the caveat, not just prose in ``evidence``.
    stale_ground_truth: bool = False
    # Set by a street-level aggregate flag producer - triage.
    # street_level_discrepancy_flags (licence data: N structurally-
    # licensable adverts found on a street against M licences the register
    # holds for it, N > M) or triage.check_room_count_inflation_street_level
    # (EPC data: advertised bedrooms exceeding every EPC-certified
    # property's habitable rooms on the street, not just the closest
    # match's) - meaning this flag did not come from matching this listing
    # to a specific address at all. What p_identity means is producer-
    # specific (see each function's docstring), but is never "chance this
    # is the property we matched" the way an address-matched flag's is.
    # Always check this before reading matched_licence_id as meaningful (it
    # will be None on these flags: there is no matched licence/EPC record,
    # that's the entire point).
    street_level_aggregate: bool = False
    # Set when this flag's identity evidence came from resolving the
    # listing's map pin (lat/lng) to an OS Open UPRN point and from there
    # to an EpcRecord (see uprn.geo_match_epc), not from text-address
    # matching (linkage.py) - a second, independent identity route, never
    # blended with the text-based posterior (CLAUDE.md invariant 1).
    # Composes with street_level_aggregate rather than replacing it: False+
    # False is today's text-address match, True+False is a confident
    # single-UPRN geo match (uprn.GEO_PRECISE_MIN_POSTERIOR cleared),
    # True+True is a geo-aggregate across several plausible nearby
    # candidates (uprn.EpcStreetMatch built from a search radius rather
    # than a shared street_key), False+True is today's existing text-based
    # street-level aggregate, unchanged. p_identity's meaning always
    # follows whichever producer set these flags - see uprn.GeoEpcMatch's
    # own docstring for what it means on a geo-sourced flag specifically.
    geo_matched: bool = False

    @property
    def p_joint(self) -> float:
        return round(self.p_identity * self.p_breach, 4)
