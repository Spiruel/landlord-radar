"""Tests for the live find-energy-certificate.service.gov.uk cross-check.

No network access (invariant 7): search_epc_by_postcode/search_epc_by_street
are the only network-touching functions here and are never called directly -
parse_epc_search_html is tested against real HTML fragments captured this
session (see epc_register.py's own module docstring for what was verified
about the live service's markup)."""

from __future__ import annotations

import datetime as dt

from landlord_radar.epc_register import guess_town_from_address, match_live_epc, parse_epc_search_html
from landlord_radar.normalise import normalise_address

# A real result row, markup verified this session against a live search.
_ONE_ROW_HTML = """
<table class="govuk-table epb-search-results">
  <tbody class="govuk-table__body">
          <tr class="govuk-table__row">
            <th scope="row" class="govuk-table__header">
              <a class="govuk-link" rel="nofollow" href="/energy-certificate/8721-6021-6670-9724-1006">
                167, Prospect Road, Totley Rise, SHEFFIELD, S17 4HY
              </a>
            </th>
            <td class="govuk-table__cell">D</td>
            <td class="govuk-table__cell date">
              <span>
                3 September 2019
              </span>
                <br /><strong class="govuk-tag govuk-tag--red govuk-!-font-weight-bold govuk-!-margin-top-1">Expired</strong>
            </td>
          </tr>
          <tr class="govuk-table__row">
            <th scope="row" class="govuk-table__header">
              <a class="govuk-link" rel="nofollow" href="/energy-certificate/9467-3875-7695-9921-3061">
                170, Prospect Road, Totley Rise, SHEFFIELD, S17 4HY
              </a>
            </th>
            <td class="govuk-table__cell">B</td>
            <td class="govuk-table__cell date">
              <span>
                24 November 2029
              </span>
            </td>
          </tr>
  </tbody>
</table>
"""

_NO_RESULTS_HTML = """
<h1 class="govuk-heading-xl">No results for ZZ99 9ZZ</h1>
"""


def test_parse_epc_search_html_extracts_both_rows():
    rows = parse_epc_search_html(_ONE_ROW_HTML)
    assert len(rows) == 2
    assert rows[0].address_raw == "167, Prospect Road, Totley Rise, SHEFFIELD, S17 4HY"
    assert rows[0].rating == "D"
    assert rows[0].valid_until == dt.date(2019, 9, 3)
    assert rows[0].expired is True
    assert rows[0].certificate_url == (
        "https://find-energy-certificate.service.gov.uk/energy-certificate/8721-6021-6670-9724-1006"
    )


def test_parse_epc_search_html_a_certificate_with_no_expired_tag_is_not_expired():
    rows = parse_epc_search_html(_ONE_ROW_HTML)
    assert rows[1].expired is False
    assert rows[1].valid_until == dt.date(2029, 11, 24)


def test_parse_epc_search_html_no_results_page_returns_empty():
    assert parse_epc_search_html(_NO_RESULTS_HTML) == []


def test_parse_epc_search_html_empty_string_returns_empty():
    assert parse_epc_search_html("") == []


def test_guess_town_from_address_skips_the_trailing_full_postcode():
    assert guess_town_from_address("167, Prospect Road, Totley Rise, SHEFFIELD, S17 4HY") == "SHEFFIELD"


def test_guess_town_from_address_skips_a_bare_outward_code():
    assert guess_town_from_address("Some Flat, S17") == "Some Flat"


def test_guess_town_from_address_handles_no_postcode_in_the_string_at_all():
    assert guess_town_from_address("1 Radford Road, Weoley Castle, BIRMINGHAM") == "BIRMINGHAM"


def test_guess_town_from_address_returns_none_for_an_unusable_string():
    assert guess_town_from_address("S17 4HY") is None
    assert guess_town_from_address("") is None


def test_match_live_epc_finds_a_confident_number_match():
    results = parse_epc_search_html(_ONE_ROW_HTML)  # 167 and 170 Prospect Road
    match = match_live_epc(normalise_address("167 Prospect Road, Sheffield, S17 4HY"), results)
    assert match is not None
    assert match.address_raw.startswith("167,")
    assert match.expired is True


def test_match_live_epc_returns_none_for_a_number_not_among_the_results():
    results = parse_epc_search_html(_ONE_ROW_HTML)
    assert match_live_epc(normalise_address("999 Prospect Road, Sheffield, S17 4HY"), results) is None


def test_match_live_epc_handles_no_results():
    assert match_live_epc(normalise_address("1 Any Road, Anytown, ZZ1 1ZZ"), []) is None
