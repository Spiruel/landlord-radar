"""Unit tests for WhatDoTheyKnow MCP client, FOI framing, and attachment parsing.
All offline (CLAUDE.md Invariant 7) using injected transports and synthetic HTML.
"""

from __future__ import annotations

import datetime as dt
import json

import pytest

from landlord_radar.wdtk import (
    WdtkMcpClient,
    build_prefilled_wdtk_url,
    frame_foi_request,
    parse_wdtk_request_attachments,
)


def test_wdtk_mcp_client_parses_sse_and_calls_tools():
    captured: list[tuple[str, dict]] = []

    def fake_transport(url: str, payload: dict) -> str:
        captured.append((url, payload))
        resp = {
            "jsonrpc": "2.0",
            "id": payload["id"],
            "result": {
                "structuredContent": {
                    "authorities": [{"name": "Manchester City Council", "url_name": "mcc"}]
                }
            },
        }
        return f"event: message\ndata: {json.dumps(resp)}\n\n"

    client = WdtkMcpClient(transport=fake_transport)
    out = client.find_authority("Manchester")
    assert out["authorities"][0]["url_name"] == "mcc"
    assert captured[0][1]["params"]["name"] == "search_authorities"
    assert captured[0][1]["params"]["arguments"] == {"query": "Manchester", "limit": 5}


def test_wdtk_mcp_client_search_hmo_responses_uses_search_expression():
    captured_args: dict = {}

    def fake_transport(_url: str, payload: dict) -> str:
        captured_args.update(payload["params"]["arguments"])
        return json.dumps({
            "jsonrpc": "2.0",
            "id": payload["id"],
            "result": {"content": [{"type": "text", "text": '{"results": []}'}]},
        })

    client = WdtkMcpClient(transport=fake_transport)
    res = client.search_hmo_responses("stockport_council", limit=5)
    assert res == {"results": []}
    assert "requested_from:stockport_council" in captured_args["search_expression"]
    assert "variety:response" in captured_args["search_expression"]


def test_frame_foi_request_includes_s232_and_excludes_names():
    framed = frame_foi_request(
        "Stockport",
        previous_snapshot_date=dt.date(2026, 4, 10),
    )
    assert framed.council == "Stockport"
    assert framed.authority_slug == "stockport_council"
    assert "2026-04-10" in framed.request_body
    # Statutory basis
    assert "section 232 of the Housing Act 2004" in framed.request_body
    assert "SI 2006/373" in framed.request_body
    # Format and column separation requirements
    assert "section 11(1)(a)" in framed.request_body
    assert "separate columns" in framed.request_body
    assert "YYYY-MM-DD" in framed.request_body
    # Names are not requested, which removes the Stockport r_500 (#incoming-3166425)
    # s.38/s.40(2) refusal ground, but a redacted release is still invited.
    assert "not asking for licence holder" in framed.request_body
    assert "Licence holder name" not in framed.request_body
    assert "section 38(1)(a)" in framed.request_body
    assert "section 40(2)" in framed.request_body
    assert "do not refuse the request as a whole" in framed.request_body
    assert framed.prefilled_url.startswith(
        "https://www.whatdotheyknow.com/new/stockport_council?"
    )


def test_parse_wdtk_request_attachments_extracts_xlsx_txt_and_external_links():
    sample_html = """
    <html><body>
      <div class="incoming correspondence" id="incoming-3375184">
        <time datetime="2026-04-10T15:18:10+01:00">10 April 2026</time>
        <div class="attachments">
          <a href="/request/registered_hmo_9/response/3375184/attach/html/3/HMO%20Public%20Register%20April%202026%20redacted.xlsx.txt.html">view_html</a>
          <a href="/request/registered_hmo_9/response/3375184/attach/3/HMO%20Public%20Register%20April%202026%20redacted.xlsx.txt?cookie_passthrough=1">Download</a>
        </div>
      </div>
      <div class="incoming correspondence" id="incoming-3590147">
        <time datetime="2026-10-12T09:00:00+01:00">12 October 2026</time>
        <p>Published at <a href="https://www.sheffield.gov.uk/sites/default/files/2026-09/hmo-licences-3-september-2026.xlsx">Sheffield HMO Register</a></p>
      </div>
    </body></html>
    """
    atts = parse_wdtk_request_attachments(sample_html, request_slug="registered_hmo_9")
    assert len(atts) == 2
    assert atts[0].incoming_id == "3375184"
    assert atts[0].snapshot_date == dt.date(2026, 4, 10)
    assert atts[0].filename == "HMO Public Register April 2026 redacted.xlsx.txt"
    assert atts[0].download_url.startswith("https://www.whatdotheyknow.com/request/registered_hmo_9/")
    assert atts[1].incoming_id == "3590147"
    assert atts[1].filename == "hmo-licences-3-september-2026.xlsx"


def test_build_prefilled_wdtk_url_encodes_parameters():
    url = build_prefilled_wdtk_url("mcc", "HMO Register", "Please send CSV", tags=["hmo", "s232"])
    assert url.startswith("https://www.whatdotheyknow.com/new/mcc?")
    assert "title=HMO%20Register" in url
    assert "default_letter=Please%20send%20CSV" in url
    assert "tags=hmo%20s232" in url


def test_ingest_manchester_ward_name_is_not_mapped_to_licence_holder(tmp_path):
    import pandas as pd
    from landlord_radar.ingest import load_register

    df = pd.DataFrame([
        {"Address of licensed HMO": "10 Wilmslow Road, Manchester, M14 5TP", "Ward Name": "Fallowfield", "Max Occupants": "6"},
        {"Address of licensed HMO": "12 Wilmslow Road, Manchester, M14 5TP", "Ward Name": "Fallowfield", "Max Occupants": "5"},
        {"Address of licensed HMO": "14 Wilmslow Road, Manchester, M14 5TP", "Ward Name": "Rusholme", "Max Occupants": "7"},
    ])
    csv_path = tmp_path / "manchester.csv"
    df.to_csv(csv_path, index=False)

    load = load_register(csv_path, council="Manchester", snapshot_date=dt.date(2026, 8, 11))
    assert "licence_holder" not in load.mapping.mapping
    assert all(lic.licence_holder is None for lic in load.licences)


def test_ingest_stockport_combined_columns_and_sheffield_1930_century_pivot(tmp_path):
    import pandas as pd
    from landlord_radar.ingest import load_register

    df = pd.DataFrame([
        {
            "HMO Address": "1 Wellington Road North, Stockport, SK4 1AA",
            "Commencement date of licence & duration of licence": "14th November 2024 - 13th November 2029 - 5 years",
            "Max no of persons or households permitted to occupy HMO": "5 People, 5 Households",
        },
        {
            "HMO Address": "3 Wellington Road North, Stockport, SK4 1AA",
            "Commencement date of licence & duration of licence": "21st day of Janurary 2025 - 20th January 2030 - 5 years",
            "Max no of persons or households permitted to occupy HMO": "6 persons, 6 households",
        },
        {
            "HMO Address": "5 Wellington Road North, Stockport, SK4 1AA",
            "Commencement date of licence & duration of licence": "10/06/2025 - 1930-06-10 - 5 years",
            "Max no of persons or households permitted to occupy HMO": "4 People, 4 Households",
        },
    ])
    xlsx_txt = tmp_path / "stockport.xlsx.txt"
    with xlsx_txt.open("wb") as fh:
        df.to_excel(fh, index=False)

    load = load_register(xlsx_txt, council="Stockport", snapshot_date=dt.date(2026, 4, 10))
    assert len(load.licences) == 3
    assert load.licences[0].issued == dt.date(2024, 11, 14)
    assert load.licences[0].expires == dt.date(2029, 11, 13)
    assert load.licences[0].max_persons == 5
    assert load.licences[0].max_households == 5
    assert load.licences[1].issued == dt.date(2025, 1, 21)
    assert load.licences[2].expires == dt.date(2030, 6, 10)


def test_find_inflight_hmo_request_detects_unanswered_recent_request():
    from landlord_radar.wdtk import find_inflight_hmo_request

    def fake_transport(_url: str, payload: dict) -> str:
        resp = {
            "jsonrpc": "2.0",
            "id": payload["id"],
            "result": {
                "structuredContent": {
                    "result": [
                        {
                            "published": "2026-10-05T12:03:16+01:00",
                            "title": "HMO register - current licences with licence holder details",
                            "link": "https://www.whatdotheyknow.com/request_event/20719466",
                            "summary": "Request sent to Birmingham City Council by Sharon Smith on 5 October 2026 . Awaiting classification",
                        },
                        {
                            "published": "2026-07-01T12:25:19+01:00",
                            "title": "HMO addresses",
                            "link": "https://www.whatdotheyknow.com/request_event/20279525",
                            "summary": "Response by Birmingham City Council to Steven Bowkett on 1 July 2026 .",
                        },
                    ]
                }
            },
        }
        return json.dumps(resp)

    client = WdtkMcpClient(transport=fake_transport)
    inflight = find_inflight_hmo_request(
        client,
        "birmingham_city_council",
        today=dt.date(2026, 10, 17),
        event_url_resolver=lambda _u: "https://www.whatdotheyknow.com/request/hmo_register_current_licences_wi#outgoing-2161717",
    )
    assert inflight is not None
    assert inflight["wdtk_request_slug"] == "hmo_register_current_licences_wi"
    assert inflight["age_days"] == 12
    assert inflight["request_url"] == "https://www.whatdotheyknow.com/request/hmo_register_current_licences_wi"


def test_wdtk_web_submitter_stages_and_submits_offline():
    from landlord_radar.wdtk import WdtkWebSubmitter

    class FakeResponse:
        def __init__(self, text: str, url: str) -> None:
            self.text = text
            self.url = url
            self.status_code = 200

        def raise_for_status(self) -> None:
            return None

    class FakeSession:
        def __init__(self, *, authenticated: bool) -> None:
            self.authenticated = authenticated
            self.cookies: dict[str, str] = {}
            self.posts: list[tuple[str, dict]] = []

        def get(self, url: str, timeout: int = 30) -> FakeResponse:
            html = """
            <html><body>
              <form id="write_form" action="/new" method="post">
                <input type="hidden" name="authenticity_token" value="csrf-1" />
                <input type="hidden" name="info_request[public_body_id]" value="375" />
              </form>
            </body></html>
            """
            return FakeResponse(html, url)

        def post(self, url: str, data: dict, allow_redirects: bool = True, timeout: int = 30) -> FakeResponse:
            self.posts.append((url, dict(data)))
            if data.get("preview") == "1":
                html = """
                <html><body>
                  <form id="preview_form" action="/new" method="post">
                    <input type="hidden" name="authenticity_token" value="csrf-2" />
                    <input type="hidden" name="info_request[tag_string]" value="hmo s232" />
                  </form>
                </body></html>
                """
                return FakeResponse(html, f"{url}")
            if self.authenticated:
                return FakeResponse(
                    "<html><body>Sent</body></html>",
                    "https://www.whatdotheyknow.com/request/foi_request_register_of_licensed_10",
                )
            html_signin = """
            <html><body>
              <form id="signin_form" action="/profile/sign_in" method="post">
                <input type="hidden" name="token" value="post-redirect-tok-99" />
              </form>
            </body></html>
            """
            return FakeResponse(html_signin, "https://www.whatdotheyknow.com/profile/sign_in")

    framed = frame_foi_request("Stockport", previous_snapshot_date=dt.date(2026, 4, 10))
    # 1. Unauthenticated -> stages PostRedirect token on WDTK server
    staged_sub = WdtkWebSubmitter(session=FakeSession(authenticated=False))
    res_staged = staged_sub.submit_request("stockport_council", framed.request_title, framed.request_body)
    assert res_staged["status"] == "staged"
    assert res_staged["wdtk_request_slug"] == "staged:post-redirect-tok-99"
    assert "token=post-redirect-tok-99" in res_staged["prefilled_url"]

    # 2. Authenticated -> dispatches request and captures live /request/<slug>
    auth_sub = WdtkWebSubmitter(session=FakeSession(authenticated=True))
    res_auth = auth_sub.submit_request("stockport_council", framed.request_title, framed.request_body)
    assert res_auth["status"] == "submitted"
    assert res_auth["wdtk_request_slug"] == "foi_request_register_of_licensed_10"
    assert res_auth["prefilled_url"].endswith("/request/foi_request_register_of_licensed_10")


def test_wdtk_web_submitter_login_derives_full_name_from_user_slug():
    from landlord_radar.wdtk import WdtkWebSubmitter

    class FakeResponse:
        def __init__(self, text: str, url: str) -> None:
            self.text = text
            self.url = url

        def raise_for_status(self) -> None:
            return None

    class FakeLoginSession:
        def get(self, url: str, timeout: int = 30) -> FakeResponse:
            return FakeResponse(
                '<html><body><form id="signin_form"><input name="authenticity_token" value="tok"/></form></body></html>',
                url,
            )

        def post(self, url: str, data: dict, allow_redirects: bool = True, timeout: int = 30) -> FakeResponse:
            return FakeResponse(
                '<html><body><div id="logged_in_bar"><a href="/user/henry_richardson/profile">Henry</a></div></body></html>',
                url,
            )

    sub = WdtkWebSubmitter(session=FakeLoginSession())
    name = sub.login("spiruel@gmail.com", "secret")
    assert name == "Henry Richardson"
    assert sub.authenticated_user == "Henry Richardson"


def test_stale_register_suppresses_and_discounts_no_licence_mandatory():
    from landlord_radar.linkage import LicenceIndex, mandatory_staleness_discount
    from landlord_radar.normalise import normalise_address
    from landlord_radar.schema import FlagKind, Listing, Tenure
    from landlord_radar.triage import (
        second_pass_stale_flags,
        street_level_discrepancy_flags,
        triage_listing,
    )

    # Multi-council index: Stockport (SK1) is stale at 190d old (2026-04-10);
    # Manchester (M14) is fresh at 67d old (2026-08-11).
    idx = LicenceIndex()
    idx.add("SK:1", normalise_address("99 Other St, Stockport, SK1 1AA"), snapshot_date=dt.date(2026, 4, 10))
    idx.add("M:1", normalise_address("99 Other Rd, Manchester, M14 5TP"), snapshot_date=dt.date(2026, 8, 11))

    sk_addr = normalise_address("Hall Street, Stockport SK1")
    m_addr = normalise_address("Ruskin Avenue, Manchester M14")
    assert idx.snapshot_date_for(sk_addr) == dt.date(2026, 4, 10)
    assert idx.snapshot_date_for(m_addr) == dt.date(2026, 8, 11)

    seen = dt.date(2026, 10, 17)
    sk_listing = Listing(
        listing_id="sk-1",
        source="openrent",
        address=sk_addr,
        bedrooms=6,
        tenure=Tenure.ROOM_ONLY,
        seen=seen,
        description="Six bed shared house",
    )
    m_listing = Listing(
        listing_id="m-1",
        source="openrent",
        address=m_addr,
        bedrooms=6,
        tenure=Tenure.ROOM_ONLY,
        seen=seen,
        description="Six bed shared house",
    )

    # 1. Second-pass stale flags: Stockport (>180d stale) gets floor discount (0.05 -> p_joint < 0.05 < 0.15)
    assert mandatory_staleness_discount(190, max_stale_days=180) == pytest.approx(0.05)
    sk_res = triage_listing(sk_listing, idx, {}, [])
    sk_second = second_pass_stale_flags(sk_res, [], max_stale_days=180)
    assert len(sk_second) == 1
    assert sk_second[0].kind is FlagKind.NO_LICENCE_MANDATORY
    assert sk_second[0].p_joint < 0.05  # well below 0.15 review queue cutoff
    assert any("STALE REGISTER WARNING" in e for e in sk_second[0].evidence)

    # Manchester (67d old <= 180d) retains a substantive provisional score (>0.40)
    m_res = triage_listing(m_listing, idx, {}, [])
    m_second = second_pass_stale_flags(m_res, [], max_stale_days=180)
    assert len(m_second) == 1
    assert m_second[0].p_joint > 0.40

    # 2. Street-level discrepancy: skips Stockport (>180d stale) entirely, flags Manchester
    discrepancy_flags = street_level_discrepancy_flags(
        [sk_listing, m_listing], idx, [], max_stale_days=180
    )
    assert [f.listing_id for f in discrepancy_flags] == ["m-1"]


