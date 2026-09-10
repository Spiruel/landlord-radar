"""Tests for reconstructing a register table from a borderless PDF.

Fixtures here are hand-built word-position dicts shaped like pdfplumber's
extract_words() output, not real PDF files - consistent with CLAUDE.md
invariant 7 (fixtures stay synthetic and inline). The geometry these
fixtures encode was reverse-engineered from real council registers (see
scripts/validate_real_registers.py for the manual check against the actual
files), but no real file is read here.
"""

from __future__ import annotations

import types

import pandas as pd
import pytest

from landlord_radar import pdf_tables
from landlord_radar.pdf_tables import (
    _assign_to_columns,
    _find_column_gutters,
    _group_lines,
    _has_digit,
    _header_block,
    _is_header_line,
    extract_table,
)


def W(text: str, x0: float, top: float = 0.0, width: float | None = None) -> dict:
    """Build one word dict in the shape pdfplumber's extract_words() returns."""
    return {"text": text, "x0": x0, "x1": x0 + (width if width is not None else len(text) * 6.0), "top": top}


def test_group_lines_separates_rows_by_vertical_position():
    words = [W("Licence", 0, top=10.0), W("type", 60, top=10.0), W("Foo", 0, top=25.0)]
    lines = _group_lines(words)
    assert len(lines) == 2
    assert [w["text"] for w in lines[0]] == ["Licence", "type"]
    assert [w["text"] for w in lines[1]] == ["Foo"]


def test_is_header_line_requires_two_distinct_markers():
    header = [W("Licence", 0), W("Property", 60), W("Address", 130)]
    assert _is_header_line(header)

    # A data row's licence-type value alone only trips one marker.
    data = [W("Additional", 0), W("HMO", 60), W("licence", 100)]
    assert not _is_header_line(data)


def test_has_digit():
    assert _has_digit([W("Licence", 0), W("start", 60), W("date", 100)]) is False
    assert _has_digit([W("18/08/2023", 0)]) is True


def test_header_block_merges_wrapped_continuation_but_not_a_data_row():
    # A header wrapped across two label-only sub-rows: "Licence reference" /
    # "number" - both should be pulled into the same header block.
    lines = [
        [W("Licence", 0, top=0), W("reference", 60, top=0), W("Property", 300, top=0)],
        [W("number", 0, top=8), W("address", 300, top=8)],
    ]
    assert _header_block(lines, 0) == {0, 1}

    # But the line after a header must not be merged if it's a real data row.
    lines2 = [
        [W("Licence", 0, top=0), W("reference", 60, top=0), W("address", 300, top=0)],
        [W("BDC-1", 0, top=8), W("10, Example Road", 300, top=8)],
    ]
    assert _header_block(lines2, 0) == {0}


def test_find_column_gutters_and_assign_to_columns_split_two_fields():
    # Two columns: a short id at x=0-30, an address starting well past x=100.
    rows = [
        [W("BDC-001", 0), W("10, Example Road, Leeds", 120)],
        [W("BDC-002", 0), W("2, Other Street, Leeds", 120)],
        [W("BDC-003", 0), W("400, Long Avenue Name, Leeds", 120)],
    ]
    gutters = _find_column_gutters(rows)
    assert len(gutters) == 1
    assert 30 < gutters[0] < 120

    assert _assign_to_columns(rows[0], gutters) == ["BDC-001", "10, Example Road, Leeds"]
    assert _assign_to_columns(rows[1], gutters) == ["BDC-002", "2, Other Street, Leeds"]


class _FakePage:
    def __init__(self, words: list[dict]):
        self._words = words

    def extract_words(self):
        return self._words


class _FakePdf:
    def __init__(self, pages: list[_FakePage]):
        self.pages = pages

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _patch_pdfplumber(monkeypatch, pages_of_words: list[list[dict]]):
    fake_pages = [_FakePage(words) for words in pages_of_words]
    monkeypatch.setattr(
        pdf_tables, "pdfplumber", types.SimpleNamespace(open=lambda path: _FakePdf(fake_pages))
    )


def _header_row(top: float = 0.0) -> list[dict]:
    return [
        W("Licence", 0, top=top), W("Ref.", 60, top=top),
        W("Property", 300, top=top), W("address", 360, top=top),
        W("Licence", 700, top=top), W("holder", 760, top=top), W("name", 820, top=top),
    ]


def test_extract_table_reconstructs_header_and_rows(monkeypatch):
    page1 = _header_row(top=0.0) + [
        W("HMO/2024/001", 0, top=20), W("12", 300, top=20), W("Ashfield", 330, top=20),
        W("Road,", 400, top=20), W("Leeds", 460, top=20), W("A", 700, top=20), W("Patel", 730, top=20),
        W("HMO/2024/002", 0, top=40), W("30", 300, top=40), W("Ashfield", 330, top=40),
        W("Road,", 400, top=40), W("Leeds", 460, top=40), W("B", 700, top=40), W("Jones", 730, top=40),
    ]
    _patch_pdfplumber(monkeypatch, [page1])

    result = extract_table("fake.pdf")
    assert isinstance(result.frame, pd.DataFrame)
    assert result.n_pages_with_data == 1
    columns = list(result.frame.columns)
    assert any("Ref" in c for c in columns)
    assert any("address" in c for c in columns)
    assert any("holder" in c for c in columns)
    assert len(result.frame) == 2
    id_col = next(c for c in columns if "Ref" in c)
    assert set(result.frame[id_col]) == {"HMO/2024/001", "HMO/2024/002"}


def test_extract_table_skips_repeated_header_on_later_pages(monkeypatch):
    page1 = _header_row(top=0.0) + [
        W("HMO/2024/001", 0, top=20), W("12", 300, top=20), W("Ashfield", 330, top=20),
        W("Road,", 400, top=20), W("Leeds", 460, top=20), W("A", 700, top=20), W("Patel", 730, top=20),
    ]
    page2 = _header_row(top=0.0) + [
        W("HMO/2024/002", 0, top=20), W("30", 300, top=20), W("Ashfield", 330, top=20),
        W("Road,", 400, top=20), W("Leeds", 460, top=20), W("B", 700, top=20), W("Jones", 730, top=20),
    ]
    _patch_pdfplumber(monkeypatch, [page1, page2])

    result = extract_table("fake.pdf")
    assert len(result.frame) == 2
    assert result.n_pages_with_data == 2


def test_extract_table_raises_when_no_header_found(monkeypatch):
    page1 = [W("Nothing", 0, top=0), W("relevant", 60, top=0), W("here", 130, top=0)]
    _patch_pdfplumber(monkeypatch, [page1])
    with pytest.raises(ValueError):
        extract_table("fake.pdf")
