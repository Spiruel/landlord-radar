#!/usr/bin/env python3
"""Fold the wrapped lines of a PDF register back into the licence they belong to.

Some councils' PDF registers (Newham, Nov 2026) wrap each cell over two or three
lines, and the PDF table parser emits every line as its own row: "93 West Road,
Stratford" and "London, E15 3PX" become two licences, the second with only the tail
of the address. Each real licence starts with a row whose licence type is a scheme
("Additional", "Mandatory", "Selective"); the wrapped lines carry the type's second
word ("HMO") or nothing. This merges every such line into the row above it:
addresses and holders are joined, and the postcode is re-read from the whole address.

    uv run python scripts/merge_wrapped_pdf_rows.py data/newham_manual_2026-11-16.csv
    uv run python scripts/sync_wdtk_registers.py --councils Newham --no-mcp

Rewrites the canonical CSV in place (the original PDFs stay in data/manual_sources/).
"""

from __future__ import annotations

import argparse
import pathlib
import re

import pandas as pd

STARTERS = ("additional", "mandatory", "selective")
POSTCODE_RE = re.compile(r"\b([A-Z]{1,2}\d[A-Z\d]?)\s*(\d[A-Z]{2})\b")
INWARD_ONLY_RE = re.compile(r"^\d[A-Z]{2}$")


# Words that end a street or place name: a line that ends without one is mid-name.
NAME_ENDS = {
    "street", "road", "avenue", "lane", "close", "way", "park", "gardens", "garden", "grove", "place",
    "square", "terrace", "crescent", "drive", "walk", "court", "mews", "hill", "rise", "row", "gate",
    "gateway", "wharf", "quay", "parade", "green", "vale", "view", "end", "yard", "boulevard", "approach",
    "path", "passage", "broadway", "circus",
}
# Words that continue a name begun on the line above ("George Hudson" / "Tower", "Canning" /
# "Town") but that also occur mid-name ("Sugar House Lane", "West Ham Lane"), so they don't
# by themselves end one.
NAME_CONTINUES = NAME_ENDS | {"house", "tower", "building", "heights", "town", "ham"}
# No address segment starts with one of these, so a line that does continues the name above.
STREET_TYPES = {"road", "street", "avenue", "lane", "close", "way", "drive", "crescent", "grove", "gardens",
                "place", "terrace", "square", "mews"}
COMPASS = {"north", "south", "east", "west", "upper", "lower", "great", "little", "new", "old"}


def _join_address(head: str, tail: str) -> str:
    """Join a wrapped address line. The parser drops line-end commas, so a real break
    ("East Ham," / "London") and a break inside a name ("4 Cunningham" / "Avenue") look
    alike; tell them apart by whether the line ends a name."""
    head, tail = head.strip().rstrip(","), tail.strip()
    if not head:
        return tail
    if not tail:
        return head
    # A postcode split across lines: "..., E16" + "2RS".
    if INWARD_ONLY_RE.match(tail) and re.search(r"\b[A-Z]{1,2}\d[A-Z\d]?$", head):
        return f"{head} {tail}"
    last_seg = head.rsplit(",", 1)[-1].strip()
    last_word = last_seg.split()[-1].lower() if last_seg.split() else ""
    first_word = tail.split()[0].strip(",").lower()
    mid_name = (
        re.fullmatch(r"\d+[A-Za-z]?", last_seg) is not None             # "2" / "Bramwell Way"
        or (re.match(r"\d+[A-Za-z]?\s", last_seg) is not None and last_word not in NAME_ENDS)  # "4 Western"
        or last_word in COMPASS                                          # "East" / "Ham"
        or (first_word in NAME_CONTINUES and last_word not in NAME_ENDS)  # "Upton" / "Park"
        or first_word in STREET_TYPES                                    # "Upton Park" / "Road"
    )
    return f"{head} {tail}" if mid_name else f"{head}, {tail}"


def merge_wrapped_rows(df: pd.DataFrame) -> pd.DataFrame:
    out: list[dict] = []
    for row in df.to_dict("records"):
        kind = str(row.get("Licence type") or "").strip().lower()
        if out and not kind.startswith(STARTERS):
            last = out[-1]
            last["Property address"] = _join_address(str(last.get("Property address") or ""),
                                                     str(row.get("Property address") or ""))
            holder = str(row.get("Licence holder") or "").strip()
            if holder and holder.lower() != "nan":
                prev = str(last.get("Licence holder") or "").strip()
                last["Licence holder"] = f"{prev} {holder}".strip() if prev and prev.lower() != "nan" else holder
            for col, val in row.items():  # fill anything the first line left empty
                if col not in ("Property address", "Licence holder", "Licence number", "Licence type") \
                        and (last.get(col) is None or str(last.get(col)) in ("", "nan")) and str(val) not in ("", "nan"):
                    last[col] = val
            continue
        out.append(dict(row))
    merged = pd.DataFrame(out, columns=df.columns)
    pcs = merged["Property address"].fillna("").str.upper().str.extract(POSTCODE_RE)
    full = (pcs[0] + " " + pcs[1]).where(pcs[0].notna())
    merged["Postcode"] = full.fillna(merged.get("Postcode"))
    return merged


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=pathlib.Path)
    args = ap.parse_args()
    df = pd.read_csv(args.csv, dtype=str, keep_default_na=False)
    merged = merge_wrapped_rows(df)
    n_pc = int(merged["Postcode"].str.match(POSTCODE_RE).sum())
    print(f"{len(df)} rows -> {len(merged)} licences; {n_pc} with a full postcode")
    print(merged["Licence type"].value_counts().to_string())
    merged.to_csv(args.csv, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
