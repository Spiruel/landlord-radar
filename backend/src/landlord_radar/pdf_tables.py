"""Reconstruct a tabular DataFrame from a borderless PDF register.

Council HMO registers are published as PDF tables at least as often as CSV or
XLSX, and just as often without ruling lines - the columns exist only because
each field was rendered starting at a consistent horizontal position. A PDF
carries no schema, so this is necessarily heuristic, but it converts the
register into the same shape (:class:`pandas.DataFrame` with real header
text) that :func:`landlord_radar.ingest.infer_columns` already knows how to
validate - so a PDF register gets exactly the same header-inference and
content-plausibility checks as a CSV or XLSX one, rather than needing
bespoke per-council parsing code.

The approach, in order:

1. Group words on the page into visual lines by vertical position.
2. Find the header line: the first line mentioning at least two of
   "licence"/"license"/"address". This is a narrow heuristic - a data row
   whose free-text fields happen to contain two of those words would be
   misread as a header - but it held across every real register this was
   tested against (Stockport, Manchester, Barking & Dagenham, Lambeth,
   Waltham Forest).
3. Merge in any immediately adjacent line that has no digits at all: some
   registers wrap a header across two sub-rows (e.g. "Licence reference" /
   "number"), and a pure-label line next to the header is far more likely to
   be its continuation than a first data row.
4. Derive column boundaries from where words actually sit, not from the
   header alone: build a horizontal occupancy profile across a sample of
   data rows and take the gaps that are empty in *every* sampled row as
   column gutters. Header words are tightly packed in some registers (short
   labels like "Licence end date" leave only 4-5pt of gap), which makes
   gap-clustering the header text on its own unreliable; the data rows
   underneath a genuine table are far more consistent about leaving their
   gutters clear.
5. Assign every word, header and data alike, to the zone its horizontal
   midpoint falls in, and join a zone's words in reading order.

Column boundaries are computed once (from the first page that has data) and
reused for the rest of the document, which assumes a single consistent
layout throughout - true for every real register seen so far, but a register
that changes layout partway through would need per-page boundaries instead.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import pdfplumber

_HEADER_MARKERS = ("licence", "license", "address")

Word = dict  # pdfplumber's extract_words() row: text, x0, x1, top, bottom, ...


def _group_lines(words: list[Word], *, y_tolerance: float = 3.0) -> list[list[Word]]:
    """Cluster words into visual lines by vertical position.

    Reading order (top to bottom, then left to right) matters downstream:
    header-continuation detection looks at the line immediately before and
    after the header line, so callers must not reorder this list.
    """
    lines: list[list[Word]] = []
    for w in sorted(words, key=lambda w: (w["top"], w["x0"])):
        if lines and abs(w["top"] - lines[-1][0]["top"]) <= y_tolerance:
            lines[-1].append(w)
        else:
            lines.append([w])
    return lines


def _is_header_line(line: list[Word]) -> bool:
    text = " ".join(w["text"] for w in line).lower()
    return sum(marker in text for marker in _HEADER_MARKERS) >= 2


def _has_digit(line: list[Word]) -> bool:
    return any(any(c.isdigit() for c in w["text"]) for w in line)


def _header_block(lines: list[list[Word]], header_idx: int) -> set[int]:
    """Indices of the header line plus any wrapped label continuation."""
    consumed = {header_idx}
    for neighbour in (header_idx - 1, header_idx + 1):
        if 0 <= neighbour < len(lines) and not _has_digit(lines[neighbour]) and len(lines[neighbour]) <= 8:
            consumed.add(neighbour)
    return consumed


def _find_column_gutters(
    data_lines: list[list[Word]], *, resolution: float = 1.0, min_gap: float = 3.0
) -> list[float]:
    """x-positions of gaps that are empty across every sampled data line."""
    if not data_lines:
        return []
    max_x = max(w["x1"] for line in data_lines for w in line)
    n_bins = int(max_x / resolution) + 2
    covered = [False] * n_bins
    for line in data_lines:
        for w in line:
            a, b = int(w["x0"] / resolution), int(w["x1"] / resolution) + 1
            for i in range(a, min(b, n_bins)):
                covered[i] = True

    gaps: list[tuple[float, float]] = []
    i = 0
    while i < n_bins:
        if not covered[i]:
            j = i
            while j < n_bins and not covered[j]:
                j += 1
            gaps.append((i * resolution, j * resolution))
            i = j
        else:
            i += 1

    # A gap touching x=0 is the page's left margin, not an inter-column gutter.
    return [(a + b) / 2 for a, b in gaps if a > 0 and (b - a) >= min_gap]


def _assign_to_columns(words: list[Word], gutters: list[float]) -> list[str]:
    columns: list[list[str]] = [[] for _ in range(len(gutters) + 1)]
    for w in sorted(words, key=lambda w: w["x0"]):
        midpoint = (w["x0"] + w["x1"]) / 2
        idx = 0
        for gutter in gutters:
            if midpoint < gutter:
                break
            idx += 1
        columns[idx].append(w["text"])
    return [" ".join(col) for col in columns]


@dataclass(slots=True)
class PdfTableExtract:
    frame: pd.DataFrame
    n_pages_with_data: int


def extract_table(path: str | object, *, gutter_sample_rows: int = 400) -> PdfTableExtract:
    """Reconstruct a register table from a PDF with no ruling lines.

    Raises ``ValueError`` if no line in the document mentions two of
    "licence"/"license"/"address" - i.e. nothing that looks like a register
    header was ever found.
    """
    header_words: list[Word] | None = None
    data_lines: list[list[Word]] = []
    pages_with_data = 0

    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            words = page.extract_words()
            if not words:
                continue
            lines = _group_lines(words)

            header_idx = next((i for i, line in enumerate(lines) if _is_header_line(line)), None)
            consumed: set[int] = set()
            if header_idx is not None:
                consumed = _header_block(lines, header_idx)
                if header_words is None:
                    header_words = [w for idx in sorted(consumed) for w in lines[idx]]
            elif header_words is None:
                continue  # no header seen yet on any page (e.g. a cover page)

            first_data_idx = (max(consumed) + 1) if consumed else 0
            page_had_data = False
            for idx, line in enumerate(lines):
                if idx in consumed or idx < first_data_idx or len(line) < 3:
                    continue
                data_lines.append(line)
                page_had_data = True
            if page_had_data:
                pages_with_data += 1

    if header_words is None:
        raise ValueError(
            f"No header row found in {path}: no line mentions two of "
            f"{_HEADER_MARKERS}, so this does not look like a register."
        )

    gutters = _find_column_gutters(data_lines[:gutter_sample_rows])
    columns = _assign_to_columns(header_words, gutters)
    rows = [_assign_to_columns(line, gutters) for line in data_lines]
    frame = pd.DataFrame(rows, columns=columns)
    return PdfTableExtract(frame=frame, n_pages_with_data=pages_with_data)
