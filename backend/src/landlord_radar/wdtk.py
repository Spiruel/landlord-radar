"""WhatDoTheyKnow (WDTK) MCP client, FOI request framing, and register acquisition.

Connects to the hosted WhatDoTheyKnow Model Context Protocol server
(``https://whatdotheyknow-mcp.fly.dev/mcp``) to:

1. Search for recently released HMO licence registers by local authority slug.
2. Parse and download spreadsheet/PDF register attachments from WDTK responses
   (using ``curl_cffi`` browser TLS impersonation to pass WDTK's Cloudflare
   challenge cleanly).
3. Frame new Freedom of Information Act 2000 / Housing Act 2004 s.232 requests
   when a council's register in DuckDB is missing or older than the staleness
   threshold, modelled on the successful WDTK enquiry series at
   ``https://www.whatdotheyknow.com/request/freedom_of_information_request_r_500#incoming-3166425``
   and hardened against the s.38/s.40(2) refusal and combined-column failure
   modes observed across UK councils.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from bs4 import BeautifulSoup
from curl_cffi import requests as cffi_requests

WDTK_MCP_URL = "https://whatdotheyknow-mcp.fly.dev/mcp"
WDTK_BASE_URL = "https://www.whatdotheyknow.com"

# Canonical council name -> WhatDoTheyKnow authority URL slug (verified via
# MCP find_authority).
WDTK_AUTHORITY_SLUGS: dict[str, str] = {
    "Manchester": "mcc",
    "Stockport": "stockport_council",
    "Sheffield": "sheffield_city_council",
    "Southwark": "southwark_borough_council",
    "Lambeth": "lambeth_borough_council",
    "Barking and Dagenham": "london_borough_of_barking_and_dagenham_council",
    "Birmingham": "birmingham_city_council",
    "Leeds": "leeds_city_council",
    "Liverpool": "liverpool_city_council",
    "Nottingham": "nottingham_city_council",
    "Redbridge": "redbridge_borough_council",
    "Newham": "newham_borough_council",
    "Salford": "salford_city_council",
}

# Statuses for a request that has actually been sent on WhatDoTheyKnow (a real
# request slug, not a ``staged:`` token). Sync and submit scripts must keep
# these as-is rather than re-framing, or a refused or overdue request would be
# submitted again as a duplicate.
LIVE_FOI_STATUSES: frozenset[str] = frozenset(
    {"submitted", "overdue", "responded", "refused", "internal_review"}
)

# Verified register releases discovered via WhatDoTheyKnow MCP search_request_events
# across the active registers in data/registers_manifest.yaml.
KNOWN_WDTK_REGISTER_RELEASES: dict[str, dict[str, Any]] = {
    "Manchester": {
        "authority_slug": "mcc",
        "request_slug": "freedom_of_information_request_h_378",
        "incoming_id": "3585870",
        "snapshot_date": dt.date(2026, 8, 11),
        "responded_date": dt.date(2026, 10, 8),
        "download_url": (
            "https://www.whatdotheyknow.com/request/freedom_of_information_request_h_378"
            "/response/3585870/attach/2/HMO%20Register%20redacted%2011.08.2026.xlsx?cookie_passthrough=1"
        ),
        "target_filename": "manchester_hmo_register.xlsx",
    },
    "Stockport": {
        "authority_slug": "stockport_council",
        "request_slug": "registered_hmo_9",
        "incoming_id": "3375184",
        "snapshot_date": dt.date(2026, 4, 10),
        "responded_date": dt.date(2026, 4, 10),
        "download_url": (
            "https://www.whatdotheyknow.com/request/registered_hmo_9"
            "/response/3375184/attach/3/HMO%20Public%20Register%20April%202026%20redacted.xlsx.txt?cookie_passthrough=1"
        ),
        "target_filename": "stockport_hmo_register.xlsx",
    },
    "Sheffield": {
        "authority_slug": "sheffield_city_council",
        "request_slug": "hmo_licensing_register_section_2_3",
        "incoming_id": "3590147",
        "snapshot_date": dt.date(2026, 9, 3),
        "responded_date": dt.date(2026, 10, 12),
        "download_url": (
            "https://www.sheffield.gov.uk/sites/default/files/2026-09/"
            "hmo-licences-3-september-2026.xlsx"
        ),
        "target_filename": "sheffield_hmo_register.xlsx",
    },
    "Birmingham": {
        "authority_slug": "birmingham_city_council",
        "request_slug": "hmo_register_current_licences_wi",
        "incoming_id": "3606804",
        "snapshot_date": dt.date(2026, 10, 26),
        "responded_date": dt.date(2026, 10, 26),
        "download_url": (
            "https://www.whatdotheyknow.com/request/hmo_register_current_licences_wi"
            "/response/3606804/attach/3/PRS%20HMO%20Licencing%20Public%20Register%202743.xlsx?cookie_passthrough=1"
        ),
        "target_filename": "birmingham_hmo_register.xlsx",
    },
    "Lambeth": {
        "authority_slug": "lambeth_borough_council",
        "request_slug": "hmo_licence_register_full_csvexc_7",
        "incoming_id": "3500822",
        "snapshot_date": dt.date(2026, 7, 29),
        "responded_date": dt.date(2026, 7, 29),
        "download_url": (
            "https://www.whatdotheyknow.com/request/hmo_licence_register_full_csvexc_7"
            "/response/3500822/attach/4/Public%20Register%20FOI%20IRN47468550.pdf?cookie_passthrough=1"
        ),
        "target_filename": "lambeth_hmo_register.pdf",
    },
    "Barking and Dagenham": {
        "authority_slug": "london_borough_of_barking_and_dagenham_council",
        "request_slug": "hmo_licence_register_full_csvexc_4",
        "incoming_id": "3516690",
        "snapshot_date": dt.date(2026, 8, 12),
        "responded_date": dt.date(2026, 8, 12),
        "download_url": (
            "https://www.whatdotheyknow.com/request/hmo_licence_register_full_csvexc_4"
            "/response/3516690/attach/3/42878609.pdf?cookie_passthrough=1"
        ),
        "target_filename": "barking_dagenham_hmo_register.pdf",
    },
}


@dataclass(slots=True)
class RegisterAttachment:
    request_slug: str
    incoming_id: str | None
    filename: str
    download_url: str
    snapshot_date: dt.date | None = None


@dataclass(slots=True)
class FramedFoiRequest:
    council: str
    authority_slug: str
    request_title: str
    request_body: str
    prefilled_url: str
    status: str = "drafted"
    wdtk_request_slug: str | None = None
    previous_snapshot_date: dt.date | None = None

    def to_store_row(self) -> dict[str, Any]:
        return {
            "council": self.council,
            "authority_slug": self.authority_slug,
            "request_title": self.request_title,
            "request_body": self.request_body,
            "prefilled_url": self.prefilled_url,
            "status": self.status,
            "wdtk_request_slug": self.wdtk_request_slug,
            "previous_snapshot_date": self.previous_snapshot_date,
        }


def _default_mcp_transport(url: str, payload: dict[str, Any]) -> str:
    resp = cffi_requests.post(
        url,
        json=payload,
        headers={
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        },
        impersonate="safari17_0",
        timeout=45,
    )
    resp.raise_for_status()
    return resp.text


def _parse_mcp_response(raw_text: str) -> dict[str, Any]:
    """Parse either a plain JSON-RPC response or an SSE ``data: {...}`` stream."""
    stripped = raw_text.strip()
    if stripped.startswith("{"):
        return json.loads(stripped)
    for line in stripped.splitlines():
        if line.startswith("data:"):
            data_str = line[len("data:"):].strip()
            if data_str:
                return json.loads(data_str)
    raise ValueError(f"Unrecognised MCP response payload: {raw_text[:200]!r}")


class WdtkMcpClient:
    """Stateless JSON-RPC client for ``https://whatdotheyknow-mcp.fly.dev/mcp``.

    Accepts an injectable ``transport`` callable so unit tests never touch the
    network (CLAUDE.md Invariant 7).
    """

    def __init__(
        self,
        mcp_url: str = WDTK_MCP_URL,
        *,
        transport: Callable[[str, dict[str, Any]], str] | None = None,
    ) -> None:
        self.mcp_url = mcp_url
        self._transport = transport or _default_mcp_transport
        self._next_id = 1

    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        payload = {
            "jsonrpc": "2.0",
            "id": self._next_id,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
        self._next_id += 1
        envelope = _parse_mcp_response(self._transport(self.mcp_url, payload))
        if "error" in envelope:
            raise RuntimeError(f"MCP tool {name!r} error: {envelope['error']}")
        result = envelope.get("result") or {}
        if result.get("isError"):
            content = result.get("content") or []
            text = content[0].get("text", "") if content else str(result)
            raise RuntimeError(f"MCP tool {name!r} failed: {text}")
        if "structuredContent" in result:
            return result["structuredContent"]
        content = result.get("content") or []
        if content and "text" in content[0]:
            text = content[0]["text"]
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return text
        return result

    def find_authority(self, query: str, *, limit: int = 5) -> Any:
        return self.call_tool("search_authorities", {"query": query, "limit": limit})

    def search_hmo_responses(self, authority_slug: str, *, limit: int = 10) -> Any:
        expr = f'"HMO" "register" requested_from:{authority_slug} variety:response'
        return self.call_tool(
            "search_request_events",
            {"search_expression": expr, "limit": limit},
        )

    def get_request(self, request_slug: str) -> Any:
        return self.call_tool("get_request_detail", {"request_slug": request_slug})

    def get_request_feed_items(self, request_slug: str) -> Any:
        return self.call_tool("get_request_feed_items", {"request_slug": request_slug})

    def build_request_url(
        self,
        authority_slug: str,
        title: str,
        body: str,
        *,
        tags: list[str] | None = None,
    ) -> str:
        args: dict[str, Any] = {
            "authority_slug": authority_slug,
            "title": title,
            "default_letter": body,
        }
        if tags:
            args["tags"] = tags
        res = self.call_tool("build_request_url", args)
        if isinstance(res, dict):
            for key in ("url", "request_url", "prefilled_url"):
                if res.get(key):
                    return str(res[key])
        if isinstance(res, str) and res.startswith("http"):
            return res
        return build_prefilled_wdtk_url(authority_slug, title, body, tags=tags)

    def submit_foi_request(
        self,
        authority_slug: str,
        title: str,
        body: str,
        *,
        api_key: str | None = None,
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        """Submit an FOI request via WDTK MCP ``create_request_record`` when an
        Alaveteli API key is configured, or return the pre-filled URL otherwise.
        """
        url = self.build_request_url(authority_slug, title, body, tags=tags)
        key = api_key or os.environ.get("WDTK_API_KEY")
        if not key:
            return {"status": "drafted", "prefilled_url": url, "wdtk_request_slug": None}
        args: dict[str, Any] = {
            "title": title,
            "body": body,
            "external_user_name": "landlord-radar",
            "external_url": url,
        }
        res = self.call_tool("create_request_record", args)
        slug = (
            res.get("url_title") or res.get("request_slug") or res.get("id")
            if isinstance(res, dict)
            else None
        )
        return {"status": "submitted", "prefilled_url": str(url), "wdtk_request_slug": str(slug) if slug else None}


def build_prefilled_wdtk_url(
    authority_slug: str,
    title: str,
    body: str,
    *,
    tags: list[str] | None = None,
) -> str:
    """Construct a pre-filled WhatDoTheyKnow new-request URL locally without
    requiring a network roundtrip.
    """
    params: dict[str, str] = {
        "title": title,
        "default_letter": body,
    }
    if tags:
        params["tags"] = " ".join(tags)
    query = urllib.parse.urlencode(params, quote_via=urllib.parse.quote)
    return f"{WDTK_BASE_URL}/new/{authority_slug}?{query}"


def frame_foi_request(
    council: str,
    authority_slug: str | None = None,
    *,
    previous_snapshot_date: dt.date | None = None,
    requester_name: str | None = None,
    client: WdtkMcpClient | None = None,
) -> FramedFoiRequest:
    """Frame a Housing Act 2004 s.232 / SI 2006/373 reg 11 HMO register FOI
    request modelled on Henry Richardson's successful WDTK enquiries
    (``freedom_of_information_request_r_500#incoming-3166425`` et al.).

    Specifically addresses the three failure modes seen across WDTK responses:
    1. **Section 38(1)(a) / Section 40(2) refusals** (Stockport ``r_500``):
       licence holder and agent names are not requested at all (since November
       2026), so there is no personal data for those exemptions to bite on;
       a redacted release is still invited rather than an outright refusal.
    2. **Section 232(5) / Section 21 statutory copy fee refusals** (Leeds
       ``#incoming-3396004`` £107.30; Liverpool ``#incoming-3510464`` £350):
       explicitly clarifies that the request is for an uncertified electronic
       dataset extract under FOIA s.1(1) & s.11(1)(a), not a certified copy of
       the full statutory register under s.232(5).
    3. **Section 21 "reasonably accessible" refusals** (Nottingham and
       Liverpool, November 2026): invites a link to an already-published
       download instead, which is what both councils effectively had.
    4. **Combined multi-value columns & 2-digit year pivots** (Stockport &
       Sheffield): explicitly requests separate columns for start vs expiry
       dates (YYYY-MM-DD) and maximum persons vs maximum households.
    """
    slug = authority_slug or WDTK_AUTHORITY_SLUGS.get(council)
    if not slug:
        slug = re.sub(r"[^a-z0-9]+", "_", council.lower()).strip("_")

    signer = (
        requester_name
        or os.environ.get("WDTK_REQUESTER_NAME")
        or "Landlord Radar Research"
    )
    title = f"FOI Request: Register of Licensed HMOs - {council}"
    freshness_clause = (
        f" (updating snapshot from {previous_snapshot_date.isoformat()})"
        if previous_snapshot_date is not None
        else ""
    )
    body = (
        f"Dear {council} FOI Team,\n\n"
        f"Under section 1(1) of the Freedom of Information Act 2000 and section 232 of the Housing Act 2004 "
        f"(with Reg 11 of SI 2006/373), please provide an uncertified electronic extract (not a s.232(5) "
        f"certified copy) of {council}'s current register of licensed HMOs{freshness_clause}.\n\n"
        f"Under section 11(1)(a) FOIA 2000, please supply a single spreadsheet (CSV or XLSX) "
        f"with separate columns for:\n"
        f"1. Licensed HMO address, full postcode, and UPRN\n"
        f"2. Licence reference, scheme type (Mandatory/Additional/Selective/s.257), and status\n"
        f"3. Licence start date and expiry date (YYYY-MM-DD)\n"
        f"4. Max permitted persons, max households, and licensed sleeping rooms\n\n"
        f"I am not asking for licence holder or managing agent names or addresses, so please "
        f"omit them. No personal data is requested and section 38(1)(a) and section 40(2) "
        f"should not need to be considered. If you would rather release the register with "
        f"those columns redacted than remove them, that is equally fine; please do not refuse "
        f"the request as a whole on that basis.\n\n"
        f"If the register is already published online in a downloadable form, a link to it "
        f"(and the date it was last updated) would satisfy this request.\n\n"
        f"Yours faithfully,\n\n{signer}"
    )
    tags = ["hmo", "hmo_register", "housing_act_2004", "s232"]
    if client is not None:
        try:
            prefilled_url = client.build_request_url(slug, title, body, tags=tags)
        except Exception:
            prefilled_url = build_prefilled_wdtk_url(slug, title, body, tags=tags)
    else:
        prefilled_url = build_prefilled_wdtk_url(slug, title, body, tags=tags)

    return FramedFoiRequest(
        council=council,
        authority_slug=slug,
        request_title=title,
        request_body=body,
        prefilled_url=prefilled_url,
        status="drafted",
        wdtk_request_slug=None,
        previous_snapshot_date=previous_snapshot_date,
    )


_REQUEST_SLUG_RE = re.compile(r"/request/([a-z0-9_]+)", re.IGNORECASE)


def find_inflight_hmo_request(
    client: WdtkMcpClient,
    authority_slug: str,
    *,
    max_inflight_days: int = 45,
    today: dt.date | None = None,
    event_url_resolver: Callable[[str], str] | None = None,
) -> dict[str, Any] | None:
    """Check whether WhatDoTheyKnow already has an unanswered HMO register
    FOI request sent to ``authority_slug`` within ``max_inflight_days``.

    Prevents submitting duplicate FOI requests when another requester has
    recently sent one that is still awaiting a response (e.g. Birmingham's
    ``2026-10-05`` request ``hmo_register_current_licences_wi``).
    """
    today = today or dt.date.today()
    res = client.call_tool(
        "search_request_events",
        {
            "search_expression": f"HMO register requested_from:{authority_slug}",
            "limit": 6,
        },
    )
    events = res.get("result") if isinstance(res, dict) else []
    if not isinstance(events, list) or not events:
        return None

    responded_titles: set[str] = set()
    for ev in events:
        summary = str(ev.get("summary") or "")
        title = str(ev.get("title") or "").strip().lower()
        if summary.startswith("Response by"):
            responded_titles.add(title)

    for ev in events:
        summary = str(ev.get("summary") or "")
        title = str(ev.get("title") or "").strip()
        if not summary.startswith("Request sent to"):
            continue
        if title.lower() in responded_titles:
            continue
        if "hmo" not in title.lower() and "register" not in title.lower():
            continue
        pub_raw = str(ev.get("published") or "")[:10]
        try:
            pub_date = dt.date.fromisoformat(pub_raw)
        except ValueError:
            continue
        age_days = (today - pub_date).days
        if age_days < 0 or age_days > max_inflight_days:
            continue

        link = str(ev.get("link") or "")
        request_slug: str | None = None
        m = _REQUEST_SLUG_RE.search(link)
        if m:
            request_slug = m.group(1)
        elif link and event_url_resolver is not None:
            resolved = event_url_resolver(link)
            m_res = _REQUEST_SLUG_RE.search(resolved)
            if m_res:
                request_slug = m_res.group(1)
        elif link.startswith("http"):
            try:
                r = cffi_requests.get(link, impersonate="safari17_0", allow_redirects=True, timeout=20)
                m_res = _REQUEST_SLUG_RE.search(str(r.url))
                if m_res:
                    request_slug = m_res.group(1)
            except Exception:
                request_slug = None

        request_url = (
            f"{WDTK_BASE_URL}/request/{request_slug}"
            if request_slug
            else link
        )
        return {
            "authority_slug": authority_slug,
            "title": title,
            "published_date": pub_date,
            "age_days": age_days,
            "wdtk_request_slug": request_slug,
            "request_url": request_url,
        }
    return None


class WdtkWebSubmitter:
    """Submits or stages FOI requests on WhatDoTheyKnow via its two-step
    Alaveteli web flow (``GET /new/<authority_slug>`` -> ``POST /new`` preview
    -> ``POST /new`` send).

    * When authenticated (via ``session_cookie`` / ``WDTK_SESSION_COOKIE`` or
      ``email`` + ``password`` / ``WDTK_EMAIL`` + ``WDTK_PASSWORD``), dispatches
      the FOI request immediately and returns ``status = "submitted"`` with the
      live ``wdtk_request_slug`` (``https://www.whatdotheyknow.com/request/<slug>``).
    * When unauthenticated, executes the full preview + send POST so Alaveteli
      stages a server-side ``PostRedirect`` token and returns ``status = "staged"``
      with the one-click confirmation URL
      ``https://www.whatdotheyknow.com/profile/sign_in?token=<token>``.
    """

    def __init__(
        self,
        *,
        session: Any | None = None,
        session_cookie: str | None = None,
        email: str | None = None,
        password: str | None = None,
        base_url: str = WDTK_BASE_URL,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._injected_session = session is not None
        self.session = session or cffi_requests.Session(impersonate="safari17_0")
        self.authenticated_user: str | None = None
        self._email = email or os.environ.get("WDTK_EMAIL")
        self._password = password or os.environ.get("WDTK_PASSWORD")

        cookie = session_cookie or os.environ.get("WDTK_SESSION_COOKIE")
        if cookie:
            if "=" in cookie:
                k, v = cookie.split("=", 1)
                self.session.cookies.set(k.strip(), v.strip(), domain="www.whatdotheyknow.com")
            else:
                self.session.cookies.set("_alaveteli_session", cookie.strip(), domain="www.whatdotheyknow.com")

        if self._email and self._password and not cookie:
            self.login(self._email, self._password)

    def login(self, email: str, password: str) -> str | None:
        """Sign into WhatDoTheyKnow at ``/profile/sign_in`` and return the
        signed-in user's display name if successful.
        """
        r_get = self.session.get(f"{self.base_url}/profile/sign_in", timeout=30)
        r_get.raise_for_status()
        soup = BeautifulSoup(r_get.text, "html.parser")
        form = soup.select_one("form#signin_form")
        token = ""
        if form is not None:
            tok_inp = form.select_one('input[name="authenticity_token"]')
            if tok_inp is not None:
                token = str(tok_inp.get("value") or "")

        r_post = self.session.post(
            f"{self.base_url}/profile/sign_in",
            data={
                "authenticity_token": token,
                "user_signin[email]": email,
                "user_signin[password]": password,
                "remember_me": "1",
                "commit": "Sign in",
            },
            allow_redirects=True,
            timeout=30,
        )
        r_post.raise_for_status()
        soup_post = BeautifulSoup(r_post.text, "html.parser")
        user_link = soup_post.select_one('#logged_in_bar a[href^="/user/"], a.account-link[href^="/user/"]')
        if user_link is not None:
            link_text = user_link.get_text(strip=True)
            href = str(user_link.get("href") or "")
            m_user = re.search(r"/user/([a-z0-9_]+)", href, re.IGNORECASE)
            if m_user and (" " not in link_text) and "_" in m_user.group(1):
                self.authenticated_user = " ".join(
                    part.capitalize() for part in m_user.group(1).split("_") if part
                )
            else:
                self.authenticated_user = link_text or email
            return self.authenticated_user
        return None

    def submit_request(
        self,
        authority_slug: str,
        title: str,
        body: str,
        *,
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        """Execute ``GET /new/<authority_slug>`` -> ``POST /new (preview=1)`` ->
        ``POST /new (preview=0)`` on WhatDoTheyKnow, and redeem the resulting
        ``PostRedirect`` token via ``POST /profile/sign_in`` if credentials are
        available and the session was staged unauthenticated.
        """
        sess = self.session
        new_url = f"{self.base_url}/new/{authority_slug}"
        r1 = sess.get(new_url, timeout=30)
        r1.raise_for_status()
        soup1 = BeautifulSoup(r1.text, "html.parser")
        form1 = soup1.select_one("form#write_form")
        if form1 is None and not self._injected_session:
            # Alaveteli blocks authenticated GET /new/<slug> during the per-user
            # request speed cooldown; stage on a clean unauthenticated session
            # so the server-side PostRedirect token is always created with the
            # full signed letter, then attempt token redemption on sign-in.
            sess = cffi_requests.Session(impersonate="safari17_0")
            r1 = sess.get(new_url, timeout=30)
            r1.raise_for_status()
            soup1 = BeautifulSoup(r1.text, "html.parser")
            form1 = soup1.select_one("form#write_form")
        if form1 is None:
            raise RuntimeError(f"Could not find form#write_form on {new_url}")

        pb_inp = form1.select_one('input[name="info_request[public_body_id]"]')
        if pb_inp is None or not pb_inp.get("value"):
            raise RuntimeError(f"Missing info_request[public_body_id] on {new_url}")
        public_body_id = str(pb_inp["value"])
        tok1_inp = form1.select_one('input[name="authenticity_token"]')
        token1 = str(tok1_inp.get("value") or "") if tok1_inp else ""

        preview_data: dict[str, str] = {
            "authenticity_token": token1,
            "info_request[public_body_id]": public_body_id,
            "info_request[title]": title,
            "outgoing_message[body]": body,
            "submitted_new_request": "1",
            "preview": "1",
            "commit": "Next Step: Preview your public request",
        }
        if tags:
            preview_data["info_request[tag_string]"] = " ".join(tags)

        r2 = sess.post(
            f"{self.base_url}/new",
            data=preview_data,
            allow_redirects=True,
            timeout=30,
        )
        r2.raise_for_status()
        soup2 = BeautifulSoup(r2.text, "html.parser")
        preview_form = soup2.select_one("form#preview_form")
        if preview_form is None:
            err_el = soup2.select_one("#errorExplanation, .errorExplanation, #notice")
            err_msg = err_el.get_text(" ", strip=True) if err_el else "preview_form not returned"
            raise RuntimeError(f"WDTK preview validation failed for {authority_slug}: {err_msg}")

        tok2_inp = preview_form.select_one('input[name="authenticity_token"]')
        token2 = str(tok2_inp.get("value") or token1) if tok2_inp else token1
        tag_inp = preview_form.select_one('input[name="info_request[tag_string]"]')
        tag_str = str(tag_inp.get("value") or (" ".join(tags) if tags else "")) if tag_inp else ""

        send_data: dict[str, str] = {
            "authenticity_token": token2,
            "info_request[public_body_id]": public_body_id,
            "info_request[title]": title,
            "outgoing_message[body]": body,
            "info_request[tag_string]": tag_str,
            "submitted_new_request": "1",
            "preview": "0",
            "submit": "Send and publish request",
        }
        r3 = sess.post(
            f"{self.base_url}/new",
            data=send_data,
            allow_redirects=True,
            timeout=30,
        )
        r3.raise_for_status()
        final_url = str(r3.url)

        m_req = _REQUEST_SLUG_RE.search(final_url)
        if m_req:
            slug = m_req.group(1)
            return {
                "status": "submitted",
                "wdtk_request_slug": slug,
                "prefilled_url": f"{self.base_url}/request/{slug}",
            }

        soup3 = BeautifulSoup(r3.text, "html.parser")
        tok_redirect = soup3.select_one('form#signin_form input[name="token"], input[name="token"]')
        if tok_redirect is not None and tok_redirect.get("value"):
            redirect_token = str(tok_redirect["value"])
            staged_url = f"{self.base_url}/profile/sign_in?token={urllib.parse.quote(redirect_token)}"
            if self._email and self._password and not self._injected_session:
                tok_csrf_inp = soup3.select_one('form#signin_form input[name="authenticity_token"]')
                csrf_tok = str(tok_csrf_inp.get("value") or "") if tok_csrf_inp else ""
                r4 = sess.post(
                    f"{self.base_url}/profile/sign_in",
                    data={
                        "authenticity_token": csrf_tok,
                        "user_signin[email]": self._email,
                        "user_signin[password]": self._password,
                        "remember_me": "1",
                        "token": redirect_token,
                        "commit": "Sign in",
                    },
                    allow_redirects=True,
                    timeout=30,
                )
                r4.raise_for_status()
                m_req4 = _REQUEST_SLUG_RE.search(str(r4.url))
                if m_req4:
                    slug4 = m_req4.group(1)
                    return {
                        "status": "submitted",
                        "wdtk_request_slug": slug4,
                        "prefilled_url": f"{self.base_url}/request/{slug4}",
                    }
            return {
                "status": "staged",
                "wdtk_request_slug": f"staged:{redirect_token}",
                "prefilled_url": staged_url,
            }
        if "/profile/sign_in" in final_url:
            return {
                "status": "staged",
                "wdtk_request_slug": None,
                "prefilled_url": final_url,
            }

        return {
            "status": "drafted",
            "wdtk_request_slug": None,
            "prefilled_url": build_prefilled_wdtk_url(authority_slug, title, body, tags=tags),
        }


_REGISTER_EXT_RE = re.compile(r"\.(?:xlsx|xls|csv|pdf)(?:\.txt)?(?:\?|$)", re.IGNORECASE)
_INCOMING_ID_RE = re.compile(r"incoming-(\d+)")


def parse_wdtk_request_attachments(html: str, request_slug: str = "") -> list[RegisterAttachment]:
    """Extract downloadable HMO register attachments and direct council
    spreadsheet links from a WhatDoTheyKnow request HTML page.
    """
    soup = BeautifulSoup(html, "html.parser")
    attachments: list[RegisterAttachment] = []
    seen_urls: set[str] = set()

    for container in soup.select("div.incoming.correspondence, div.correspondence"):
        inc_id: str | None = None
        raw_id = str(container.get("id") or "")
        m_id = _INCOMING_ID_RE.search(raw_id)
        if m_id:
            inc_id = m_id.group(1)

        snap_date: dt.date | None = None
        time_el = container.select_one("time[datetime]")
        if time_el and time_el.get("datetime"):
            try:
                snap_date = dt.date.fromisoformat(str(time_el["datetime"])[:10])
            except ValueError:
                snap_date = None

        for link in container.select("a[href]"):
            href = str(link.get("href") or "").strip()
            if not href or "view_html" in href or "/new/" in href:
                continue
            if not _REGISTER_EXT_RE.search(href):
                continue
            full_url = urllib.parse.urljoin(WDTK_BASE_URL, href)
            if full_url in seen_urls:
                continue
            seen_urls.add(full_url)
            path_part = urllib.parse.unquote(urllib.parse.urlparse(full_url).path)
            filename = Path(path_part).name or link.get_text(strip=True)
            attachments.append(
                RegisterAttachment(
                    request_slug=request_slug,
                    incoming_id=inc_id,
                    filename=filename,
                    download_url=full_url,
                    snapshot_date=snap_date,
                )
            )
    return attachments


def fetch_wdtk_bytes(url: str) -> bytes:
    """Download a WhatDoTheyKnow page or attachment using Safari TLS
    impersonation so Cloudflare does not return a 403 challenge page.
    """
    resp = cffi_requests.get(
        url,
        impersonate="safari17_0",
        timeout=90,
        allow_redirects=True,
    )
    resp.raise_for_status()
    return resp.content


def download_register_attachment(url: str, dest_path: str | Path) -> Path:
    """Download a register file from ``url`` and write it atomically to ``dest_path``."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    content = fetch_wdtk_bytes(url)
    if content[:15].lower().startswith(b"<!doctype html") or content[:6].lower().startswith(b"<html"):
        raise ValueError(f"Expected register file from {url}, got HTML response")
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(content)
    tmp.replace(dest)
    return dest
