"""UK address normalisation.

The whole system rests on this module. Register entries, listings and EPC rows
all arrive as free text written by different people to different conventions,
and everything downstream is only as good as the canonical form produced here.

Design notes
------------
* We deliberately do *not* try to resolve to a single "true" address. We produce
  a structured canonical form and let :mod:`landlord_radar.linkage` reason
  probabilistically about which register entries a listing could refer to.
* Multi-unit register entries ("Flats 1-6, 23 Example Road") are expanded to
  their constituent units by :func:`expand_unit_ranges`, because a licence for
  the building is not a licence for each flat and the count matters.
* Sub-building information is kept separate from the primary number. A listing
  for "Flat 3, 23 Example Road" and a licence for "23 Example Road" are a
  *partial* match, not a full one, and that distinction carries most of the
  discriminating power in flat-heavy stock.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Postcodes
# ---------------------------------------------------------------------------

# Deliberately permissive: we want to recover postcodes from dirty text, and
# validate separately. Handles missing space, lowercase, and O/0 confusion.
# A segment that is only a postcode or a postcode district ("LE2", "L7 8SE").
_POSTCODE_ONLY_RE = re.compile(r"^\s*[A-Z]{1,2}[0-9][A-Z0-9]?(\s*[0-9][A-Z]{2})?\s*$", re.IGNORECASE)
_POSTCODE_RE = re.compile(
    r"\b(?P<outward>[A-Z]{1,2}[0-9][A-Z0-9]?)\s*(?P<inward>[0-9][A-Z]{2})\b",
    re.IGNORECASE,
)

# Outward code on its own, as OpenRent and Rightmove often publish ("LS6").
_OUTWARD_ONLY_RE = re.compile(r"\b(?P<outward>[A-Z]{1,2}[0-9][A-Z0-9]?)\b", re.IGNORECASE)


def parse_postcode(text: str) -> tuple[str | None, str | None]:
    """Return ``(outward, inward)``, either of which may be ``None``.

    A full postcode is worth roughly 15 bits of information in a UK context, so
    recovering even the outward code from a vague listing is high value.
    """
    if not text:
        return None, None
    m = _POSTCODE_RE.search(text)
    if m:
        return m.group("outward").upper(), m.group("inward").upper()
    # No full postcode. Look for a bare outward code, but only if it appears as
    # its own token surrounded by non-street context, to avoid matching house
    # numbers or flat identifiers.
    for m in _OUTWARD_ONLY_RE.finditer(text.upper()):
        token = m.group("outward")
        if any(ch.isdigit() for ch in token) and any(ch.isalpha() for ch in token):
            return token, None
    return None, None


# ---------------------------------------------------------------------------
# Street type canonicalisation
# ---------------------------------------------------------------------------

_STREET_TYPES = {
    "road": "rd", "rd": "rd",
    "street": "st", "st": "st", "str": "st",
    "avenue": "ave", "ave": "ave", "av": "ave",
    "lane": "ln", "ln": "ln",
    "drive": "dr", "dr": "dr",
    "close": "cl", "cl": "cl",
    "grove": "gv", "gv": "gv",
    "terrace": "ter", "terr": "ter", "ter": "ter",
    "place": "pl", "pl": "pl",
    "court": "ct", "ct": "ct",
    "crescent": "cres", "cres": "cres",
    "gardens": "gdns", "gdn": "gdns", "gdns": "gdns", "garden": "gdns",
    "square": "sq", "sq": "sq",
    "walk": "wlk", "wlk": "wlk",
    "way": "way",
    "hill": "hill",
    "park": "pk", "pk": "pk",
    "mount": "mt", "mt": "mt",
    "view": "vw", "vw": "vw",
    "rise": "rise",
    "mews": "mews",
    "parade": "pde", "pde": "pde",
    "buildings": "bldgs", "bldgs": "bldgs",
    "north": "n", "south": "s", "east": "e", "west": "w",
}

_NOISE_TOKENS = {
    "the", "of", "uk", "england", "wales",
    # Locality words that appear inconsistently and add no discriminating power
    # once postcode is known.
    "city", "centre", "center",
}

_SUB_BUILDING_WORDS = {
    "flat", "flats", "apartment", "apartments", "apt", "unit", "units",
    "room", "rooms", "bedsit", "studio", "annexe", "annex", "maisonette",
}

_FLOOR_WORDS = {
    "basement": "bsmt", "lower": "lower", "ground": "gf", "first": "1f",
    "second": "2f", "third": "3f", "fourth": "4f", "top": "top", "attic": "attic",
    "gff": "gf", "fff": "1f",
}

_PUNCT_RE = re.compile(r"[^\w\s/&-]")
_WS_RE = re.compile(r"\s+")


def _tokens(text: str) -> list[str]:
    text = text.lower().replace("'", "")
    text = _PUNCT_RE.sub(" ", text)
    return [t for t in _WS_RE.sub(" ", text).strip().split(" ") if t]


# ---------------------------------------------------------------------------
# Primary number and suffix
# ---------------------------------------------------------------------------

_NUMBER_SUFFIX_RE = re.compile(r"^(?P<num>\d{1,5})(?P<suffix>[a-z]?)$")
_LETTER_NUMBER_UNIT_RE = re.compile(r"^[a-z]\d{1,4}$")
_POSITIONAL_UNIT_WORDS = {"over", "above", "rear", "front", "upper", "lower", "top"}
_RANGE_RE = re.compile(r"^(?P<lo>\d{1,5})\s*(?:-|to|/)\s*(?P<hi>\d{1,5})$")


@dataclass(frozen=True, slots=True)
class CanonAddress:
    """Canonical, comparable form of a UK address.

    ``street_key`` is the normalised street name with the type abbreviated, so
    "Example Road" and "Example Rd" collapse to ``"example rd"``.
    ``primary_number`` is the building number on the street; ``sub_building`` is
    the flat/room/floor identifier within it.
    """

    street_key: str | None
    primary_number: int | None
    number_suffix: str | None
    sub_building: str | None
    postcode_outward: str | None
    postcode_inward: str | None
    building_name: str | None = None
    raw: str = ""
    # Set when the source described a range of units, e.g. "Flats 1-6".
    unit_count_hint: int | None = None

    @property
    def postcode(self) -> str | None:
        if self.postcode_outward and self.postcode_inward:
            return f"{self.postcode_outward} {self.postcode_inward}"
        return self.postcode_outward

    @property
    def number_key(self) -> str | None:
        if self.primary_number is None:
            return None
        return f"{self.primary_number}{self.number_suffix or ''}"

    @property
    def is_street_only(self) -> bool:
        """True when we know the street but not which building on it.

        This is the normal case for OpenRent and much of Rightmove, and it is
        the reason the pipeline is probabilistic rather than a simple join.
        """
        return self.street_key is not None and self.primary_number is None

    def blocking_keys(self) -> list[str]:
        """Cheap keys for candidate generation. Recall matters more than
        precision here; scoring does the discriminating."""
        keys: list[str] = []
        if self.postcode_inward and self.postcode_outward:
            keys.append(f"pc:{self.postcode_outward}{self.postcode_inward}")
        if self.postcode_outward and self.street_key:
            keys.append(f"ow_st:{self.postcode_outward}|{self.street_key}")
        if self.street_key:
            keys.append(f"st:{self.street_key}")
            first = self.street_key.split(" ")[0]
            if len(first) > 3:
                keys.append(f"stp:{first}")
        return keys


_COMPASS = {"n", "s", "e", "w"}
# Post towns (and county words) that registers run on after the street.
_POST_TOWNS = {
    "liverpool", "london", "greater", "nottingham", "cheltenham", "glos", "gloucestershire",
    "bristol", "birmingham", "manchester", "sheffield", "leicester", "bath", "ilford",
    "barking", "dagenham", "stockport", "merseyside", "middlesex",
}
_TYPE_WORDS = {v for v in _STREET_TYPES.values()} - _COMPASS


def _drop_trailing_locality(canon: list[str]) -> list[str]:
    """Cut a town run on after the street: "empress rd liverpool" -> "empress rd".

    Only words after the last street-type word go, and a compass word straight
    after it stays. A street that is only a type word ("the parade") is left alone.
    """
    canon = list(canon)
    while len(canon) > 1 and canon[-1] in _POST_TOWNS:  # "ashfield liverpool", "x london greater london"
        canon.pop()
    idx = [i for i, t in enumerate(canon) if t in _TYPE_WORDS and i > 0]
    if not idx:
        return canon
    i = idx[-1]
    end = i + 1
    if end < len(canon) and canon[end] in _COMPASS:
        end += 1
    return canon[:end]


_ORDINAL_RE = re.compile(r"^\d{1,2}(st|nd|rd|th)$")


def _drop_floor_phrase(tokens: list[str]) -> list[str]:
    """"2nd floor 38 goldhurst terrace" -> "38 goldhurst terrace" (a floor named before the number)."""
    if len(tokens) >= 3 and tokens[1] == "floor" and (_ORDINAL_RE.match(tokens[0]) or tokens[0] in _FLOOR_WORDS):
        return tokens[2:]
    return tokens


def _leading_number(tokens: list[str]) -> bool:
    if not tokens:
        return False
    return bool(_NUMBER_SUFFIX_RE.match(tokens[0]) or _RANGE_RE.match(tokens[0]))


def _parse_sub_building(tokens: list[str]) -> tuple[str | None, list[str], int | None]:
    """Extract a sub-building identifier from the leading tokens.

    Returns ``(sub_building, remaining_tokens, unit_count_hint)``.
    """
    if not tokens:
        return None, tokens, None

    # Floor descriptions: "ground floor flat", "basement flat".
    if tokens[0] in _FLOOR_WORDS:
        floor = _FLOOR_WORDS[tokens[0]]
        rest = tokens[1:]
        while rest and rest[0] in {"floor", "flat", "fl"}:
            rest = rest[1:]
        return floor, rest, None

    if tokens[0] in _SUB_BUILDING_WORDS:
        rest = tokens[1:]
        if not rest:
            return tokens[0], rest, None
        # "flats 1-6" / "rooms 1 to 5"
        joined = " ".join(rest[:3])
        rng = _RANGE_RE.match(rest[0]) or _RANGE_RE.match(joined.split(",")[0].strip())
        if rng is None and len(rest) >= 3:
            rng = _RANGE_RE.match(f"{rest[0]}-{rest[2]}") if rest[1] in {"-", "to"} else None
        if rng:
            lo, hi = int(rng.group("lo")), int(rng.group("hi"))
            consumed = 1 if _RANGE_RE.match(rest[0]) else 3
            if hi >= lo:
                return f"{tokens[0]} {lo}-{hi}", rest[consumed:], hi - lo + 1
        m = _NUMBER_SUFFIX_RE.match(rest[0])
        if m:
            return f"{tokens[0]} {rest[0]}", rest[1:], None
        # "Flat A, 46 Addison Street" / "Flat Over, 12 Alfreton Road": a
        # lettered or positional unit with no digit. Left unconsumed, the
        # identifier became the street key ("a", "over") and the real street
        # and number were lost - common in Nottingham's register.
        if (
            (len(rest[0]) == 1 and rest[0].isalpha())
            or rest[0] in _POSITIONAL_UNIT_WORDS
            or _LETTER_NUMBER_UNIT_RE.match(rest[0])  # "Flat B416"
        ):
            return f"{tokens[0]} {rest[0]}", rest[1:], None
        return tokens[0], rest, None

    # Bare "3A, 23 Example Road" style where the first token is a flat letter.
    return None, tokens, None


def normalise_address(raw: str, *, postcode_hint: str | None = None) -> CanonAddress:
    """Parse a free-text UK address into :class:`CanonAddress`.

    ``postcode_hint`` lets callers supply a postcode held in a separate column,
    which is common in council register exports.
    """
    # Excel exports escape line breaks as "_x000D_"; a line break separates address parts.
    raw = re.sub(r"(?i)_x000d_|[\r\n]+", ", ", raw or "").strip(" ,")
    # "Flat 2 (third Floor Flat) 184, ...": a bracketed note about the unit isn't address.
    raw = re.sub(r"\([^)]*\)", " ", raw)
    outward, inward = parse_postcode(raw)
    if postcode_hint and not inward:
        h_out, h_in = parse_postcode(postcode_hint)
        outward, inward = h_out or outward, h_in or inward

    # Strip the postcode from the working text so it cannot be mistaken for a
    # building number.
    work = _POSTCODE_RE.sub(" ", raw)

    # Split on commas: the first non-empty segment usually holds sub-building
    # and/or number, the next holds the street.
    segments = [s.strip() for s in work.split(",") if s.strip()]
    if not segments:
        return CanonAddress(None, None, None, None, outward, inward, raw=raw)

    tokens = _tokens(segments[0])
    sub_building, tokens, unit_hint = _parse_sub_building(tokens)
    tokens = _drop_floor_phrase(tokens)

    # If the first segment is exhausted by the sub-building, move to the next.
    seg_idx = 0
    while not tokens and seg_idx + 1 < len(segments):
        seg_idx += 1
        tokens = _tokens(segments[seg_idx])
        if sub_building is None:
            sub_building, tokens, unit_hint = _parse_sub_building(tokens)

    primary_number: int | None = None
    number_suffix: str | None = None
    building_name: str | None = None

    # "Flat 7, Westbridge House, 1 Holland Street": a named building sits
    # between the unit and the numbered street. Without this the building
    # name became the street key, so a licence filed this way never counted
    # towards its real street (common in Nottingham's selective register).
    if (
        tokens
        and not _leading_number(tokens)
        and seg_idx + 1 < len(segments)
        and _leading_number(_tokens(segments[seg_idx + 1]))
    ):
        building_name = " ".join(_STREET_TYPES.get(t, t) for t in tokens)
        seg_idx += 1
        tokens = _tokens(segments[seg_idx])

    # "Sequoia House 18, Quebec Way" / "Second Floor Flat D 63, Bedford Road": the number
    # ends this segment and the street is the next one.
    if (
        tokens
        and len(tokens) > 1
        and seg_idx + 1 < len(segments)
        and _NUMBER_SUFFIX_RE.match(tokens[-1])
        and not _leading_number(tokens)
        and not _leading_number(_tokens(segments[seg_idx + 1]))
        and any(t.isalpha() for t in _tokens(segments[seg_idx + 1]))
    ):
        m_end = _NUMBER_SUFFIX_RE.match(tokens[-1])
        primary_number = int(m_end.group("num"))
        number_suffix = m_end.group("suffix") or None
        if building_name is None:
            building_name = " ".join(_STREET_TYPES.get(t, t) for t in tokens[:-1])
        seg_idx += 1
        tokens = _tokens(segments[seg_idx])

    if tokens and primary_number is None:
        # A leading range on the street itself: "23-25 Example Road" is one
        # building holding of two plots; keep the low number and record the hint.
        rng = _RANGE_RE.match(tokens[0])
        if rng is None and len(tokens) >= 3 and tokens[1] == "-":
            rng = _RANGE_RE.match(f"{tokens[0]}-{tokens[2]}")
            if rng:
                tokens = [f"{tokens[0]}-{tokens[2]}"] + tokens[3:]
        if rng:
            primary_number = int(rng.group("lo"))
            hi = int(rng.group("hi"))
            if unit_hint is None and hi >= primary_number:
                unit_hint = hi - primary_number + 1
            tokens = tokens[1:]
        else:
            m = _NUMBER_SUFFIX_RE.match(tokens[0])
            if m:
                primary_number = int(m.group("num"))
                number_suffix = m.group("suffix") or None
                tokens = tokens[1:]

    # Whatever remains, plus any later segments before the locality, is street.
    street_tokens = list(tokens)
    street_seg = seg_idx
    if not street_tokens and seg_idx + 1 < len(segments):
        street_seg = seg_idx + 1
        street_tokens = _tokens(segments[seg_idx + 1])
        # "23, Sequoia House 18, Quebec Way": the lone number was the flat; the building's
        # number ends the next segment and the street follows.
        if (
            len(street_tokens) > 1
            and street_seg + 1 < len(segments)
            and _NUMBER_SUFFIX_RE.match(street_tokens[-1])
            and not _leading_number(street_tokens)
            and any(t.isalpha() for t in _tokens(segments[street_seg + 1]))
            and not _leading_number(_tokens(segments[street_seg + 1]))
            and primary_number is not None
        ):
            m_end = _NUMBER_SUFFIX_RE.match(street_tokens[-1])
            if sub_building is None:
                sub_building = f"flat {primary_number}{number_suffix or ''}"
            if building_name is None:
                building_name = " ".join(_STREET_TYPES.get(t, t) for t in street_tokens[:-1])
            primary_number = int(m_end.group("num"))
            number_suffix = m_end.group("suffix") or None
            street_seg += 1
            street_tokens = _tokens(segments[street_seg])
        m = _NUMBER_SUFFIX_RE.match(street_tokens[0]) if street_tokens else None
        if m:
            primary_number = primary_number or int(m.group("num"))
            number_suffix = number_suffix or (m.group("suffix") or None)
            street_tokens = street_tokens[1:]

    street_tokens = [t for t in street_tokens if t not in _NOISE_TOKENS]
    canon_tokens = [_STREET_TYPES.get(t, t) for t in street_tokens]
    # A register line with no commas ("83 Empress Road Liverpool L7 8SE") runs the
    # town on after the street. When the street came from the last segment of a line
    # ending in a postcode, drop what follows its type word, keeping a compass word
    # ("Brookland Road West"). Lines without a postcode (EPC address fields) keep
    # names such as "Avenue Road Extension" whole.
    if street_seg == len(segments) - 1 and _POSTCODE_RE.search(raw):
        canon_tokens = _drop_trailing_locality(canon_tokens)
    elif street_seg < len(segments) - 1 and all(_POSTCODE_ONLY_RE.match(x) for x in segments[street_seg + 1:]):
        # An advert's "Cavendish Road Leicester, LE2": only a postcode follows the street,
        # and a known post town runs on after its type word. Drop just the town words.
        idx = [i for i, t in enumerate(canon_tokens) if t in _TYPE_WORDS and i > 0]
        if idx and idx[-1] + 1 < len(canon_tokens) and all(t in _POST_TOWNS for t in canon_tokens[idx[-1] + 1:]):
            canon_tokens = canon_tokens[: idx[-1] + 1]

    # If nothing numeric was found and the leading tokens look like a name
    # ("Rosebank House"), record it as a building name.
    if building_name is None and primary_number is None and canon_tokens and len(canon_tokens) > 2:
        if canon_tokens[-1] in {"house", "hall", "lodge", "villas", "manor"}:
            building_name = " ".join(canon_tokens)

    street_key = " ".join(canon_tokens) if canon_tokens else None
    if street_key in {"", "flat", "room"}:
        street_key = None

    return CanonAddress(
        street_key=street_key,
        primary_number=primary_number,
        number_suffix=number_suffix,
        sub_building=sub_building,
        postcode_outward=outward,
        postcode_inward=inward,
        building_name=building_name,
        raw=raw,
        unit_count_hint=unit_hint,
    )


# ---------------------------------------------------------------------------
# Unit range expansion
# ---------------------------------------------------------------------------

_EXPAND_RE = re.compile(r"^(?P<word>[a-z]+)\s+(?P<lo>\d+)-(?P<hi>\d+)$")


def expand_unit_ranges(addr: CanonAddress, *, max_units: int = 40) -> list[CanonAddress]:
    """Expand ``Flats 1-6, 23 Example Road`` into six single-unit addresses.

    Register exports use ranges heavily. Expanding them means a listing for
    "Flat 4" can match exactly rather than fuzzily, and it also gives an honest
    denominator when counting licensed units in a building.
    """
    if not addr.sub_building:
        return [addr]
    m = _EXPAND_RE.match(addr.sub_building)
    if not m:
        return [addr]
    lo, hi = int(m.group("lo")), int(m.group("hi"))
    if hi < lo or (hi - lo + 1) > max_units:
        return [addr]
    word = m.group("word").rstrip("s")
    out: list[CanonAddress] = []
    for n in range(lo, hi + 1):
        out.append(
            CanonAddress(
                street_key=addr.street_key,
                primary_number=addr.primary_number,
                number_suffix=addr.number_suffix,
                sub_building=f"{word} {n}",
                postcode_outward=addr.postcode_outward,
                postcode_inward=addr.postcode_inward,
                building_name=addr.building_name,
                raw=addr.raw,
                unit_count_hint=None,
            )
        )
    return out


@dataclass(slots=True)
class NormalisationStats:
    """Kept so ingest quality is measurable rather than assumed."""

    total: int = 0
    no_street: int = 0
    no_number: int = 0
    no_postcode: int = 0
    expanded_units: int = 0
    problems: list[str] = field(default_factory=list)

    def observe(self, addr: CanonAddress) -> None:
        self.total += 1
        if addr.street_key is None:
            self.no_street += 1
            self.problems.append(addr.raw)
        if addr.primary_number is None:
            self.no_number += 1
        if addr.postcode_outward is None:
            self.no_postcode += 1

    def summary(self) -> dict[str, float | int]:
        t = max(self.total, 1)
        return {
            "total": self.total,
            "street_parse_rate": round(1 - self.no_street / t, 4),
            "number_parse_rate": round(1 - self.no_number / t, 4),
            "postcode_rate": round(1 - self.no_postcode / t, 4),
            "expanded_units": self.expanded_units,
        }


# ---------------------------------------------------------------------------
# Display: street keys and addresses back to readable text
# ---------------------------------------------------------------------------

_STREET_TYPE_WORDS = {
    "rd": "Road", "st": "Street", "ave": "Avenue", "ln": "Lane", "dr": "Drive", "cl": "Close",
    "gv": "Grove", "ter": "Terrace", "pl": "Place", "ct": "Court", "cres": "Crescent",
    "gdns": "Gardens", "sq": "Square", "wlk": "Walk", "pk": "Park", "mt": "Mount", "vw": "View",
    "pde": "Parade", "bldgs": "Buildings",
}
_COMPASS_WORDS = {"n": "North", "s": "South", "e": "East", "w": "West"}
_SMALL_WORDS = {"and", "of", "on", "the", "upon", "in", "under", "le", "la", "de"}
_WORD_RE = re.compile(r"[A-Za-z0-9'&-]+")
_POSTCODE_TEXT_RE = re.compile(r"^[A-Z]{1,2}\d[A-Z\d]?(?:\s*\d[A-Z]{2})?$", re.IGNORECASE)


def _title_word(w: str, first: bool) -> str:
    lw = w.lower()
    if not first and lw in _SMALL_WORDS:
        return lw
    if _POSTCODE_TEXT_RE.match(w) and any(ch.isdigit() for ch in w):
        return w.upper()
    if re.match(r"^\d[a-z]{2}$", lw) and lw[1:] not in ("st", "nd", "rd", "th"):
        return w.upper()  # inward half of a postcode: "8ry" -> "8RY", but "3rd" stays
    if lw.startswith("mc") and len(lw) > 2:
        return "Mc" + lw[2:].capitalize()
    # "o'neill" -> "O'Neill", "bishop's" -> "Bishop's", "saxe-coburg" -> "Saxe-Coburg"
    out = "-".join(p[:1].upper() + p[1:] for p in lw.split("-"))
    m = re.match(r"^([a-z])'([a-z]{2,})$", lw)
    if m:
        out = f"{m.group(1).upper()}'{m.group(2).capitalize()}"
    return out


def title_case_text(text: str) -> str:
    """Title-case a lowercase or ALL-CAPS address, keeping postcodes in capitals."""
    i = 0

    def repl(m: re.Match) -> str:
        nonlocal i
        w = _title_word(m.group(0), first=(i == 0))
        i += 1
        return w

    return _WORD_RE.sub(repl, text)


def display_address(text: str | None) -> str | None:
    """Readable form of an address: ALL-CAPS or all-lowercase text is title-cased."""
    if not text:
        return text
    letters = [c for c in text if c.isalpha()]
    if letters and (all(c.isupper() for c in letters) or all(c.islower() for c in letters)):
        return title_case_text(text)
    return text


def display_street(street_key: str | None, *sources: str | None) -> str:
    """The street's name as people write it, from its normalised key.

    Looks for the street in `sources` (the advert or EPC address, say) and uses that
    spelling, title-cased if it is in capitals; otherwise expands the abbreviated
    type ("rd" -> "Road") and title-cases the key.
    """
    if not street_key:
        return ""
    key = street_key.split()
    for src in sources:
        if not src:
            continue
        words = [(m.start(), m.end(), m.group(0)) for m in _WORD_RE.finditer(src)]
        canon = []
        for a, b, w in words:
            t = w.lower().replace("'", "")
            canon.append(None if t in _NOISE_TOKENS else _STREET_TYPES.get(t, t))
        for i in range(len(words)):
            got: list[str] = []
            j = i
            while j < len(words) and len(got) < len(key):
                if canon[j] is not None:
                    got.append(canon[j])
                    if got[-1] != key[len(got) - 1]:
                        break
                j += 1
            if got == key and canon[i] is not None:
                found = src[words[i][0]:words[j - 1][1]]
                return display_address(found) or found
    out = []
    for n, t in enumerate(key):
        last = n == len(key) - 1
        if t in _STREET_TYPE_WORDS and n > 0:
            out.append(_STREET_TYPE_WORDS[t])
        elif t in _COMPASS_WORDS and last and n > 0:
            out.append(_COMPASS_WORDS[t])
        elif t == "st" and n == 0:
            out.append("St")
        else:
            out.append(_title_word(t, first=(n == 0)))
    return " ".join(out)
