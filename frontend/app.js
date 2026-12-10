(function () {
  "use strict";

  const WATCHLIST_KEY = "lr_saved_watchlist_v2";
  const THEME_KEY = "lr_theme_v2";
  const TUTORIAL_COOKIE = "lr_tutorial_dismissed";

  const ALLOWED_TIERS = new Set(["likely_illegal", "high_priority"]);

  const TIER_ORDER = {
    likely_illegal: 3,
    high_priority: 2,
  };

  const TIER_COLORS = {
    likely_illegal: "#b91c1c",
    high_priority: "#b45309",
  };

  const TIER_PLAIN_LABELS = {
    likely_illegal: "Likely Illegal",
    high_priority: "High Priority",
  };

  const state = {
    data: null,
    view: "properties",
    tier: "ALL",
    search: "",
    council: "ALL",
    rule: "ALL",
    sortBy: "illegal_first",
    svOnly: false,
    svCheckedOnly: false,
    savedOnly: false,
    selectedId: null,
    selectedAgent: null,
    savedSet: loadSavedSet(),
    tutStep: 0,
    activeRoleTab: "tenant",
    councilSearch: "",
    councilSort: "name",
  };

  function loadSavedSet() {
    try {
      const raw = localStorage.getItem(WATCHLIST_KEY);
      return raw ? new Set(JSON.parse(raw).map(String)) : new Set();
    } catch {
      return new Set();
    }
  }

  function saveWatchlist() {
    try {
      localStorage.setItem(WATCHLIST_KEY, JSON.stringify(Array.from(state.savedSet)));
    } catch {}
  }

  function hasTutorialDismissed() {
    return document.cookie.split(";").some((p) => p.trim().startsWith(`${TUTORIAL_COOKIE}=1`));
  }

  function setTutorialDismissed() {
    document.cookie = `${TUTORIAL_COOKIE}=1; max-age=31536000; path=/; SameSite=Lax`;
  }

  function esc(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function safeHttpUrl(u) {
    const s = String(u == null ? "" : u).trim();
    return /^https?:\/\//i.test(s) ? s : "";
  }

  // A value as a JS string literal inside an inline handler attribute
  // (onclick="f(${jsArg(x)})"): JSON quoting survives apostrophes, esc() the attribute.
  function jsArg(str) {
    return esc(JSON.stringify(String(str == null ? "" : str)));
  }

  function copyText(text, okMsg) {
    const str = String(text == null ? "" : text);
    const fallback = () => {
      const ta = document.createElement("textarea");
      ta.value = str;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      let copied = false;
      try { copied = document.execCommand("copy"); } catch {}
      ta.remove();
      showToast(copied ? okMsg : "Could not copy automatically. Please copy manually.");
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(str).then(() => showToast(okMsg)).catch(fallback);
    } else {
      fallback();
    }
  }

  function daysBetween(isoDateStr) {
    if (!isoDateStr) return null;
    const clean = String(isoDateStr).slice(0, 10);
    const t = Date.parse(clean + "T00:00:00Z");
    if (Number.isNaN(t)) return null;
    const now = new Date();
    const todayUtc = Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate());
    return Math.max(0, Math.round((todayUtc - t) / 86400000));
  }

  function fmtDate(isoDateStr) {
    if (!isoDateStr) return "Not recorded";
    const clean = String(isoDateStr).slice(0, 10);
    const d = new Date(clean + "T00:00:00Z");
    if (Number.isNaN(d.getTime())) return clean;
    return d.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
  }

  function fmtDateLong(isoDateStr) {
    if (!isoDateStr) return "Not recorded";
    const clean = String(isoDateStr).slice(0, 10);
    const d = new Date(clean + "T00:00:00Z");
    if (Number.isNaN(d.getTime())) return clean;
    return d.toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
  }

  function openrentUrl(p) {
    const safe = safeHttpUrl(p.url);
    if (safe) return safe;
    const num = String(p.listing_id || "").replace(/^openrent-/, "");
    return `https://www.openrent.co.uk/${encodeURIComponent(num)}`;
  }

  function pct(val) {
    return `${Math.round((Number(val) || 0) * 100)}%`;
  }

  function formatLikelihoodSummary(point, ci95) {
    const hasRange = Array.isArray(ci95) && (ci95[1] - ci95[0]) > 0.005;
    if (hasRange) {
      if (Math.round((Number(point) || 0) * 100) <= Math.round(ci95[0] * 100)) {
        return `Estimated breach likelihood: ${pct(ci95[0])}–${pct(ci95[1])} (cautious lower-end estimate: ${pct(point)})`;
      }
      return `Estimated breach likelihood: ${pct(point)} (plausible range: ${pct(ci95[0])}–${pct(ci95[1])})`;
    }
    return `Estimated breach likelihood: ${pct(point)}`;
  }

  function cleanIdentityNote(note) {
    if (!note) return "";
    return String(note)
      .replace(/Our copy of [^.]*?accounts for an estimated 100% of its licences after allowing for address-matching misses of [^%]+%\.\s*Assuming roughly \d+% of licensable HMOs in England are unlicensed, we scale this estimate down to 100% of its initial value\./gi, "")
      .replace(/\s{2,}/g, " ")
      .trim();
  }

  function cleanStalenessNote(note) {
    if (!note) return "";
    return String(note).replace(/register-age discount/gi, "estimated likelihood the property remains unlicensed");
  }

  function ruleExplanationOnly(f, meta) {
    const desc = (meta && meta.plain_desc) || "";
    if (!desc) return "";
    if (f.kind === "lapsed_licence") {
      return "Letting an HMO after its council licence expires without a pending renewal is a breach of Part 2 of the Housing Act 2004.";
    }
    return desc
      .replace(/\s*We found no valid licence for this property on the council's register\.?/gi, "")
      .replace(/\s*No renewal appears in our copy of the register\.?/gi, "")
      .replace(/\s*Official government records show an F or G energy certificate and no matching exemption\.?/gi, "")
      .trim();
  }

  function normalizeSearchQuery(raw) {
    const s = String(raw || "").trim();
    if (!s) return "";
    // Allow pasting full OpenRent URLs such as https://www.openrent.co.uk/.../3120645
    const urlMatch = /openrent\.co\.uk\/[^\s]*?\/(\d{5,9})(?:[/?#]|$)/i.exec(s);
    if (urlMatch) return `openrent-${urlMatch[1]}`;
    const numOnly = /^#?(\d{6,9})$/.exec(s);
    if (numOnly) return `openrent-${numOnly[1]}`;
    return s.toLowerCase();
  }

  function evidenceStrengthLabel(p) {
    const tier = p.verdict_tier || "high_priority";
    if (tier === "likely_illegal") return "Strong Evidence";
    return "Needs Council Check";
  }

  function buildProofPills(p) {
    const pills = [];
    if (isSvMatched(p)) {
      const door = confirmBasis(p) === "number" && p.sv_verification && p.sv_verification.door_number_read
        ? `Door #${p.sv_verification.door_number_read} confirmed`
        : "Street View matched";
      pills.push(`<span class="chip sv-confirmed">✓ ${esc(door)}</span>`);
    } else if (p.street_alternative_status === "stronger_match") {
      const counts = parseStreetCounts(p.street_alternative_note || "");
      pills.push(`<span class="chip fresh">✓ Whole street checked (${counts.n ? `${counts.n} homes, ` : ""}0 licences)</span>`);
    } else if (svWasCompared(p)) {
      pills.push(`<span class="chip sv-checked">Street View checked</span>`);
    } else {
      const ab = addressBasis(p);
      pills.push(`<span class="chip ${ab.cls}">${esc(ab.label)}</span>`);
    }
    if (p.register_snapshot_date) {
      const regDays = daysBetween(p.register_snapshot_date);
      const regCls = p.register_status || "fresh";
      pills.push(`<span class="chip ${regCls}">Register ${regDays != null ? `${regDays}d old` : fmtDate(p.register_snapshot_date)}</span>`);
    }
    return pills.join("");
  }

  function buildDossierTakeaway(p) {
    if (p.shadow_hmo_role === "lead") {
      return "Standard register checks could not settle this listing, but the advert's wording and pricing match patterns seen in unlicensed shared houses.";
    }
    const dispAddr = p.determined_address || p.address || "this property";
    const street = String(p.address || "").split(",")[0].trim() || "this street";
    const council = p.council || "the council";
    const regSnap = p.register_snapshot_date ? fmtDateLong(p.register_snapshot_date) : "";
    const top = topFlag(p.calibrated_flags) || (p.calibrated_flags || []).find((f) => f.status !== "paused") || null;
    if (top && top.scope === "licence") {
      if (isSvConfirmed(p)) {
        return `${dispAddr} was matched from advert photos, and no valid licence appears on ${council}'s register copy${regSnap ? ` (${regSnap})` : ""}.`;
      }
      if (p.street_alternative_status === "stronger_match") {
        return `No building on ${street} holds a covering licence on ${council}'s register copy${regSnap ? ` (${regSnap})` : ""}.`;
      }
      return `No covering licence was confirmed for this let on ${council}'s register copy${regSnap ? ` (${regSnap})` : ""}.`;
    }
    if (top && top.kind === "mees_breach") {
      return `Official energy records link ${dispAddr} to a Band ${p.epc_current_band || "F or G"} certificate with no registered exemption.`;
    }
    if (top && top.kind === "lapsed_licence") {
      return `${council}'s register records an expired HMO licence for ${dispAddr} with no logged renewal.`;
    }
    if (top && top.kind === "over_occupancy") {
      return `The advert offers ${p.bedrooms || "more"} bedrooms, exceeding the capacity permitted on ${dispAddr}'s council licence.`;
    }
    if (top && top.label) {
      return `${top.label} flagged for ${dispAddr} (${council}).`;
    }
    return `Active housing compliance alert for ${dispAddr} (${council}).`;
  }

  // A Street View check only counts if there was an exterior advert photo to
  // compare against Street View. When it was skipped (interior photos only,
  // no coverage), the page says nothing about Street View for that house.
  function svWasCompared(p) {
    const sv = p && p.sv_verification;
    return Boolean(sv && sv.status && sv.has_exterior_photo && sv.target_similarity != null);
  }

  // How the address is known. We only treat a house as identified when there
  // is evidence for its address (explicit: a Street View photo match or an
  // EPC record; implicit: every building on the street fails the same test),
  // so a landlord is never accused on a guessed door.
  // Numbers the method text quotes, from the published data (street_identity.public_fit),
  // so the text can't drift from the model. The fallback is the model's own default.
  function streetFit() {
    const f = ((state.data || {}).method_numbers || {}).street_identity || {};
    return {
      r: f.r_used != null ? Number(f.r_used) : 8,
      rMle: f.r_mle != null ? Number(f.r_mle) : null,
      ci: Array.isArray(f.r_ci95) ? f.r_ci95.map(Number) : null,
      nCases: f.n_mixed_street_cases != null ? Number(f.n_mixed_street_cases) : null,
      pStreet: f.p_street_known != null ? Number(f.p_street_known) : 0.95,
    };
  }

  function addressBasis(p) {
    const catalog = (state.data && state.data.rule_catalog) || {};
    const active = (p.calibrated_flags || []).filter((f) => f.status !== "paused");
    const addrFlags = active.filter((f) => ["licence", "door"].includes((catalog[f.kind] || {}).scope));
    const sv = p.sv_verification || {};
    const street = String(p.address || "").split(",")[0].trim() || "this street";
    const note = p.street_alternative_note || "";
    const counts = parseStreetCounts(note);
    const kMatch = /(\d+) address\(es\) on this street (?:satisfy|could clear)/i.exec(note);
    const doorMatch = /door\(s\) ([^)]+)\)/i.exec(note);
    const simPct = (v) => (v != null ? `${Math.round(v * 100)}%` : null);
    const pIdAddr = addrFlags.reduce((m, f) => Math.max(m, Number(f.p_identity) || 0), 0);

    // (a) Findings about the advert wording or listing pattern itself.
    if (active.length && !addrFlags.length) {
      return {
        key: "advert",
        label: "Address not needed",
        cls: "missing",
        headline: "Exact house number not needed.",
        summary: "This finding relies only on the advert's wording and price.",
        bullets: [],
        limitations: "",
        text: "Based on the advert wording and price, not a door number.",
      };
    }

    // (b) Street View locked the address to a specific house.
    if (isSvConfirmed(p)) {
      const door = sv.sv_reverse_address || p.determined_address || "this property";
      const links = [];
      if (safeHttpUrl(p.epc_url) && String(p.epc_url).includes("/energy-certificate/")) links.push(["View energy certificate", p.epc_url]);
      if (safeHttpUrl(p.streetview_url)) links.push(["Open Street View", p.streetview_url]);
      const bullets = [];
      const hasFrameNbr = sv.view_set && (sv.view_set.houses || []).length > 1;
      const svWhen = sv.verified_at ? ` on ${fmtDateLong(sv.verified_at)}` : "";

      if (confirmBasis(p) === "number") {
        const photoLeads = sv.contrast_margin != null && sv.contrast_margin > 0;
        bullets.push(["House number", `Advert photos show door ${sv.door_number_read}, matching ${door}.`]);
        bullets.push(["Street View check", photoLeads
          ? `Street View imagery${svWhen} matches ${door} more closely than neighbouring houses.`
          : `Street View imagery${svWhen} shows look-alike neighbours and does not contradict door ${sv.door_number_read}.`]);
      } else {
        bullets.push(["Photo match", `Checked${svWhen}, the exterior photo matches ${door} more closely than neighbouring houses.`]);
        if (simPct(sv.contrast_similarity)) {
          bullets.push(["Closest neighbour", "The nearest look-alike neighbour was less similar."]);
        }
      }
      if (hasFrameNbr) {
        bullets.push(["Adjacent houses", "Our estimate allows for neighbouring doors visible in the same street view frame."]);
      }
      return {
        key: "confirmed",
        label: confirmBasis(p) === "number" ? "Confirmed by house number" : "Matched on Street View",
        cls: "fresh",
        headline: confirmBasis(p) === "number"
          ? `Identified as ${door} from advert photos.`
          : `Matched to ${door} on Google Street View.`,
        summary: "",
        bullets,
        limitations: `Likelihood of identifying the correct property: ${pct(pIdAddr)}.${hasFrameNbr ? " Adjacent homes appear in the same frame." : ""}`,
        links,
        text: `Linked to ${door} via ${confirmBasis(p) === "number" ? "visible house number" : "Street View photo match"}.`,
      };
    }

    // (c) Whole-street check with zero compatible licences.
    if (p.street_alternative_status === "stronger_match") {
      const nTxt = counts.n ? `all ${counts.n} buildings` : "every building";
      return {
        key: "street",
        label: "Whole street checked",
        cls: "fresh",
        headline: `No licensed properties found on ${street}.`,
        summary: `Checked ${nTxt} on ${street}; the exact door number does not change this finding.`,
        bullets: [],
        limitations: `Estimated likelihood the advert names the right street: ${pct(pIdAddr)}. Remaining doubt is whether our register copy is complete.`,
        text: `No licensed properties found among ${nTxt} on ${street}.`,
      };
    }

    // (d) Street with some compliant or licensed houses.
    if (p.street_alternative_status === "weaker_match") {
      const sw = p.street_sweep || null;
      const lets = p.street_lets || null;
      const k = kMatch ? Number(kMatch[1]) : null;
      const doors = doorMatch ? ` (such as number ${doorMatch[1]})` : "";
      const kTxt = k ? `${k} building${k === 1 ? "" : "s"}` : "Some buildings";
      const bullets = [];
      let techBits = [];
      if (sw && sw.n_plausible != null) {
        techBits.push(
          `Our street model treats licensed homes as ${Number(sw.r || streetFit().r).toFixed(1)} times as likely to advertise room by room.`
          + (sw.n_holder_match ? ` A licence matches the advertiser's name on ${sw.n_holder_match === 1 ? "one house" : `${sw.n_holder_match} houses`}.` : "")
        );
      }
      if (lets && lets.at_least_unlicensed > 0) {
        bullets.push(["Concurrent adverts", `${lets.n_lets} shared lets appeared on ${street} at once against ${lets.n_legal_places} licensed places.`]);
        techBits.push(`Because at least ${lets.at_least_unlicensed} concurrent advert${lets.at_least_unlicensed === 1 ? " is" : "s are"} unlicensed, each advert's licensed probability is capped.`);
      }
      const unlicSummary = sw && sw.n_plausible != null
        ? `Out of ${sw.n_plausible} plausible buildings on ${street}, ${Math.max(0, sw.n_plausible - sw.n_compliant)} hold no covering licence.`
        : `${kTxt} on ${street}${doors} could legally cover this let.`;
      return {
        key: pIdAddr >= 0.85 ? "few" : "unsettled",
        label: pIdAddr >= 0.85 ? "Few legal options on street" : "House number not yet settled",
        cls: pIdAddr >= 0.85 ? "fresh" : "aging",
        headline: pIdAddr >= 0.85
          ? `Only ${kTxt.toLowerCase()} on ${street} could cover this let.`
          : `${kTxt} on ${street} hold licences; exact door not confirmed.`,
        summary: unlicSummary,
        bullets,
        limitations: `Estimated likelihood this advert is an unlicensed property on ${street}: ${pct(pIdAddr)}. We cannot rule out those licensed homes without a door number.`,
        technical: techBits.join(" "),
        text: `${kTxt} on ${street} could cover this let.`,
      };
    }

    // (e) Explicit house number in advert title/address.
    if (/^\s*\d+[a-z]?\s/i.test(String(p.address || ""))) {
      const doorPart = String(p.address).split(",")[0].trim();
      return {
        key: "advert-number",
        label: "House number in advert",
        cls: "fresh",
        headline: `Advert lists ${doorPart}.`,
        summary: "We checked this door number directly against council and energy records.",
        bullets: [],
        limitations: "The number comes from the advert itself and is not confirmed on Street View.",
        text: `Advert states ${doorPart}.`,
      };
    }

    // (f) Matched via official EPC record.
    if (p.epc_match_label === "Confirmed Door Match" && p.determined_postcode_type === "exact_door" && p.determined_address) {
      return {
        key: "epc",
        label: "Matched via energy certificate",
        cls: "fresh",
        headline: `Matched to ${p.determined_address} via its energy certificate.`,
        summary: `Official energy records link this listing to ${p.determined_address}${p.epc_lmk_key ? ` (Certificate ${p.epc_lmk_key})` : ""}.`,
        bullets: [],
        limitations: p.has_closer_non_epc_uprn
          ? "Another building nearby lacks an energy certificate, so this match carries some uncertainty."
          : "Record matching is an estimate without Street View or site inspection.",
        text: `Matched to ${p.determined_address} via its EPC record.`,
      };
    }

    return {
      key: "street",
      label: "Street known, house unconfirmed",
      cls: "aging",
      headline: `Street-level location only (${street}).`,
      summary: "The advert names the street without a house number.",
      bullets: [],
      limitations: "Confidence stays reduced until Street View or council checks confirm the door.",
      text: "Advert names the street without a house number.",
    };
  }

  // What a confirmed match rests on. "number": a house number read in the advert's
  // photos fits the door (Street View only had to not contradict it); "photo": the
  // advert photo matched Street View of the house clearly better than its neighbours.
  function confirmBasis(p) {
    const sv = p.sv_verification || {};
    return sv.door_number_read && ["door_number", "pin_target"].includes(sv.match_source) ? "number" : "photo";
  }

  function isSvConfirmed(p) {
    const sv = p.sv_verification;
    return Boolean(sv && sv.has_exterior_photo && sv.status === "confirmed_match");
  }

  function isSvMatched(p) {
    return svWasCompared(p) && isSvConfirmed(p);
  }

  // Small print for the address box when the Street View photo check ran but didn't
  // match the advert to a house. Not a badge: a check without a match settles nothing.
  function svNoMatchNote(p) {
    if (!svWasCompared(p) || isSvConfirmed(p)) return "";
    const sv = p.sv_verification;
    const when = sv.verified_at ? ` on ${fmtDate(sv.verified_at)}` : "";
    if (sv.door_run && (sv.door_run.houses || []).some((h) => h.img_rel)) {
      return `Street View photo check run${when}: no single-house match, but it narrowed the advert photo to a few next-door houses. Photos under Street View below.`;
    }
    const why = sv.status === "refuted_wrong_uprn"
      ? (sv.has_exterior_photo
        ? "the advert photo didn't match the suggested house, so it was ruled out"
        : "the view from the advert's own Street View link points at a different house, so the suggested one was ruled out")
      : "it couldn't tell which house the advert shows";
    return `Street View photo check run${when}: no match (${why}). Details under Street View below.`;
  }

  function hasSvComparePhotos(p) {
    const sv = p && p.sv_verification;
    return Boolean(svWasCompared(p) && sv.openrent_img_rel && sv.sv_target_img_rel);
  }

  function isFullUkPostcode(pc) {
    return /^[A-Z]{1,2}\d[A-Z\d]?\s+\d[A-Z]{2}$/i.test(String(pc || "").trim());
  }

  let toastTimer = null;
  function showToast(msg) {
    let el = document.getElementById("lr-toast");
    if (!el) {
      el = document.createElement("div");
      el.id = "lr-toast";
      el.className = "lr-toast";
      document.body.appendChild(el);
    }
    el.textContent = msg;
    el.classList.add("show");
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 4200);
  }

  // Keep only High Priority / Likely Illegal properties published by the backend.
  function isPublicAlertProperty(p) {
    if (!ALLOWED_TIERS.has(p.verdict_tier)) return false;
    const activeFlags = p.calibrated_flags || [];
    return activeFlags.length > 0;
  }

  // Parse street sweep counts ("Checked all N building(s)... K address(es) on this street satisfy")
  function parseStreetCounts(note) {
    const mN = /Checked all (\d+) building/i.exec(note || "");
    const mK = /(\d+) address\(es\) on this street (?:satisfy|could clear)/i.exec(note || "");
    return {
      n: mN ? Number(mN[1]) : null,
      k: mK ? Number(mK[1]) : 0,
    };
  }

  // Clean theme-matched SVG showing street-wide buildings checked vs legal doors
  function buildStreetCheckSvg(p) {
    const st = p.street_alternative_status || "neutral";
    if (st !== "stronger_match" && st !== "weaker_match") return "";
    const { n, k } = parseStreetCounts(p.street_alternative_note || "");
    const totalShown = n != null && n > 0 ? Math.min(10, Math.max(3, n)) : 8;
    const legalShown = st === "stronger_match" ? 0 : Math.min(totalShown - 1, Math.max(1, k));
    const greenIdx = legalShown > 0 ? Math.floor(totalShown / 2) : -1;

    const w = 520;
    const h = 74;
    const step = w / totalShown;
    let houses = "";
    for (let i = 0; i < totalShown; i++) {
      const cx = i * step + step / 2;
      const isLegal = legalShown > 0 && i >= greenIdx && i < greenIdx + legalShown;
      const stroke = isLegal ? "var(--ok)" : "var(--illegal)";
      const fill = isLegal ? "var(--ok-bg)" : "var(--illegal-bg)";
      const mark = isLegal ? "✓" : "✕";
      houses += `
        <g transform="translate(${cx - 14}, 18)">
          <polygon points="14,0 28,12 0,12" fill="${fill}" stroke="${stroke}" stroke-width="1.6"/>
          <rect x="3" y="12" width="22" height="19" rx="1.5" fill="${fill}" stroke="${stroke}" stroke-width="1.6"/>
          <text x="14" y="9" text-anchor="middle" font-size="10" font-weight="800" fill="${stroke}">${mark}</text>
        </g>
      `;
    }

    const nLabel = n != null ? `${n} building${n === 1 ? "" : "s"}` : "every building";
    const summary = st === "stronger_match"
      ? `Checked ${nLabel} on this street: none has a licence or record that would clear the finding, so on the records it applies whichever house is advertised.`
      : `Checked ${nLabel} on this street: ${k} could clear at least one finding if the advert were for them, so address certainty is discounted proportionally.`;

    return `
      <div class="street-svg-strip">
        <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(summary)}">
          <line x1="8" y1="68" x2="${w - 8}" y2="68" stroke="var(--border-strong)" stroke-width="1.4" stroke-dasharray="4 3"/>
          ${houses}
        </svg>
        ${st === "stronger_match" ? "" : `<div class="street-svg-caption">${esc(summary)}</div>`}
      </div>
    `;
  }

  // The whole process as a decision tree, for the "How This Was Worked Out" panel.
  // Outcomes: clear (landlord's favour), pause (can't be checked), next (carry on),
  // flag (a finding), hp (High Priority), lead (for a person to check, never published alone).
  function buildDecisionTreeHtml() {
    const O = (type, text) => ({ out: [type, text] });
    const B = (when, rest) => Object.assign({ when }, rest);
    const stages = [
      { title: "Collect the advert", note: "Each advert gives a street, postcode district, map pin, bedroom count, wording and photos. It almost never gives a house number. The map pin isn't necessarily where the home is, so it only directs the search (where Street View looks first) and can hold a claim back; it never decides which house a finding is about." },
      { title: "Which council is it in?", node: { q: "Taken from the home's own location, never from whichever register covers the area:", b: [
        B("A full postcode is given", O("next", "Council from the EPC certificates for that postcode")),
        B("The district is split between councils, but one council holds 97%+ of the advert's own street", O("next", "That council")),
        B("One council holds at least 97% of the postcode district", O("next", "That council")),
        B("None of these", O("pause", "Licence findings paused: council unknown")),
      ] } },
      { title: "Does the let need a licence?", node: { q: "From the advert's wording and the council's licensing areas:", b: [
        B("Purpose-built student block or social landlord (Housing Act 2004, Sch. 14)", O("clear", "No licence finding")),
        B("Let to one family, with no sharers", O("clear", "No HMO licence finding")),
        B("5+ people in 2+ households: sharers, rent per room, students (a whole-house let needs 3 kinds of evidence; “bills included” and “no students” don't count)", O("next", "Needs a mandatory HMO licence")),
        B("3–4 sharers in an additional-licensing area", O("next", "Needs an additional licence")),
        B("Any rental in a selective-licensing area", O("next", "Needs a selective licence")),
        B("No licence needed", O("next", "Only the other checks (step 7)")),
      ] } },
      { title: "Do we hold the right register?", node: { q: "The home's own council's register, checked for the scheme it needs:", b: [
        B("Not that council's register, or it doesn't list this kind of licence (e.g. it holds HMO licences only)", O("pause", "Paused")),
        B("The snapshot is over 180 days old", O("pause", "Paused (younger snapshots lose confidence with age)")),
        B("Our copy holds fewer licences than it should: below the council's own count, or with gaps in the licences' issue dates (such as the latest months missing)", O("next", "Confidence scaled down by the measured share (the lower of the two)")),
        B("Current and complete", O("next", "Carry on")),
      ] } },
      { title: "Which house is it?", node: { q: "Do we know the house number?", b: [
        B("<strong>Yes</strong>: in the advert, read from its photos, or from a Street View photo match (step 6)", { sub: { q: "Is that house on the register (by address or UPRN)?", b: [
          B("Yes, and the advert fits the licence: no more rooms than it allows, fewer, or no size recorded", O("clear", "Licensed: cleared")),
          B("Yes, but the advert offers more bedrooms than the licence allows people (by 2 or more), or more than its licensed rooms", O("hp", "Over its licence, s.72(2): a lead, at most High Priority")),
          B("Yes, but the licence has expired with no renewal", O("flag", "Expired licence")),
          B("No", O("flag", "No licence, s.72(1). Houses next door in the same photo that hold a licence take their share off")),
        ] } }),
        B("<strong>No</strong>: street only", { sub: { q: "Is the street a real street in this district?", b: [
          B("A misspelling that closely matches exactly one street in the district", O("next", "Read as that street")),
          B("Not a street in this district (a district, building or typo)", O("clear", "No street-wide claim: the address can't be trusted")),
          B("Real, but the map pin is over 150 m from it (the pin can hold a claim back, never make one)", O("clear", "No street-wide claim")),
          B("Yes", { sub: { q: "How many licences are on this street, in this postcode district?", b: [
          B("None", O("flag", "Unlicensed whichever house it is; what's left to doubt is whether the advert names the right street, and the register's completeness")),
          B("Some", { sub: { q: "Could any licensed house be this let?", b: [
            B("Yes: one is licensed for at least the advert's size, or its size isn't recorded, or it's split into licensed flats (a selective-only licence does not clear a Part 2 HMO)", O("lead", "Weighed house by house: each licensed home counts several times as likely to be the advert as each unlicensed home that could hold it (a weight fitted from adverts whose house is known), capped at 28% on mixed streets")),
            B("No: every licensed house is licensed for fewer people than the advert offers", O("hp", "Unlicensed, or over its licence: an offence either way. The weaker of the two confidences is used")),
          ] } }),
          B("Also: separate lets by different landlords, advertised at the same time, outnumber the homes that could make them legal", O("lead", "At least the difference must be unlicensed; no let's chance of being a legal one can exceed legal homes ÷ lets")),
          ] } }),
        ] } }),
      ] } },
      { title: "Street View check", node: { q: "Street View starts looking near the map pin (the pin only directs the search). The advert's outside photo, or a house number in its photos, decides:", b: [
        B("The photo matches one house clearly better than its neighbours", O("next", "House known: back to step 5, with the houses next door in the same photo keeping their share")),
        B("The photo matches a house that holds a licence, or passes the check", O("clear", "Cleared")),
        B("The photo shows a different house from the one suggested", O("clear", "Findings from the suggested house's records dropped")),
        B("Look-alike terrace: narrowed to a stretch of houses", O("next", "Each viewed house weighted by how well it matches the photo; the finding counts the share on houses it holds for (at most 90%)")),
        B("No outside photo", O("next", "No change")),
      ] } },
      { title: "Other checks (no licence involved)", node: { q: "From the EPC register and the advert itself:", b: [
        B("EPC band F or G, and the exemptions register checked", O("flag", "Cold home (MEES); the house is in doubt if the advert's own band disagrees")),
        B("EPC band F or G, exemptions register not checked", O("pause", "Paused")),
        B("More bedrooms than the EPC's habitable rooms, or rooms below the legal minimum size", O("lead", "Room count or size (supporting evidence)")),
        B("“No DSS” style wording", O("lead", "Indicator only: noted on adverts already High Priority or above; does not affect probabilities or tier")),
        B("Shadow-HMO model score", O("lead", "Never published on its own unless standard checks cannot settle the property and the model scores 50%+")),
      ] } },
      { title: "Score and publish", formula: "certainty = chance it's the right house × chance the breach is real × how current the register is", node: { q: "Each step above gives the doubt to the landlord. Then:", b: [
        B("More likely than not (50%+), a licence or house finding (not advert wording), and Street View confirmed the house or every building on the street fails", O("flag", "Likely Illegal: published")),
        B("A legal finding above 28% (likelier to be illegal than a licensable HMO picked at random in England), or a supporting finding of 60%+ about a house 85%+ certain, backed by another finding", O("hp", "High Priority: published")),
        B("At least 20%", O("lead", "Needs Verification: not published")),
        B("Below 20%, cleared or paused", O("clear", "Not published")),
      ] } },
    ];
    const LABEL = { clear: "cleared", pause: "paused", next: "next", flag: "finding", hp: "high priority", lead: "lead only" };
    const node = (n) => `
      <div class="dt-q">${n.q}</div>
      <ul class="dt-branches">${n.b.map((br) => `
        <li>
          <div class="dt-row"><span class="dt-when">${br.when}</span>${br.out ? `<span class="dt-out dt-${br.out[0]}"><span class="dt-tag">${LABEL[br.out[0]]}</span>${br.out[1]}</span>` : ""}</div>
          ${br.sub ? node(br.sub) : ""}
        </li>`).join("")}
      </ul>`;
    const legend = Object.entries(LABEL).map(([k, v]) => `<span class="dt-out dt-${k} dt-legend-chip"><span class="dt-tag">${v}</span></span>`).join("");
    return `
      <div class="dt-card">
        <h3>The whole process as a decision tree</h3>
        <p class="dt-intro">How an advert becomes a published alert, or doesn't. At every fork where the evidence leaves room for an innocent explanation, the advert takes the innocent branch.</p>
        <div class="dt-legend">${legend}</div>
        <ol class="dt-flow">
          ${stages.map((st, i) => `
            <li class="dt-stage">
              <div class="dt-stage-head"><span class="dt-num">${i + 1}</span>${st.title}</div>
              ${st.note ? `<p class="dt-note">${st.note}</p>` : ""}
              ${st.formula ? `<p class="method-formula">${st.formula}</p>` : ""}
              ${st.node ? node(st.node) : ""}
            </li>`).join("")}
        </ol>
      </div>`;
  }

  // Native theme-matched SVG explainer cards for the "How This Was Worked Out" modal
  function buildMethodDiagramsHtml() {
    const fit = streetFit();
    // Chance an advert is one of the unlicensed homes when one home of n is licensed.
    const oneOf = (n) => Math.round(100 * (n - 1) / (n - 1 + fit.r));
    const fitTxt = fit.rMle != null
      ? `they turned out to be licensed homes about ${fit.rMle.toFixed(1)} times as often as chance would give${fit.nCases ? ` (${fit.nCases} adverts)` : ""}. We use the cautious end of that estimate, ${fit.r.toFixed(1)}`
      : `until there are enough of them we use a cautious ${fit.r.toFixed(1)}`;
    const svgStreet = `
      <svg viewBox="0 0 360 112" style="width:100%;height:auto;" aria-hidden="true">
        <rect x="4" y="4" width="352" height="104" rx="6" fill="var(--bg-1)" stroke="var(--border)"/>
        <text x="14" y="21" font-size="10.5" font-weight="700" fill="var(--text-0)">All doors checked before flagging:</text>
        <g transform="translate(18,32)">
          ${[0, 1, 2, 3, 4, 5].map((i) => {
            const x = i * 54;
            const ok = i === 3;
            const c = ok ? "var(--ok)" : "var(--illegal)";
            const bg = ok ? "var(--ok-bg)" : "var(--illegal-bg)";
            return `
              <polygon points="${x + 18},0 ${x + 34},13 ${x + 2},13" fill="${bg}" stroke="${c}" stroke-width="1.5"/>
              <rect x="${x + 5}" y="13" width="26" height="22" fill="${bg}" stroke="${c}" stroke-width="1.5"/>
              <text x="${x + 18}" y="29" text-anchor="middle" font-size="11" font-weight="800" fill="${c}">${ok ? "✓" : "✕"}</text>
            `;
          }).join("")}
        </g>
        <line x1="16" y1="74" x2="344" y2="74" stroke="var(--border-strong)" stroke-dasharray="4 3"/>
        <text x="16" y="92" font-size="9.5" fill="var(--text-1)">1 legal door → give landlord benefit of the doubt · 0 legal doors → breach regardless of door #</text>
      </svg>
    `;

    const svgProb = `
      <svg viewBox="0 0 360 112" style="width:100%;height:auto;" aria-hidden="true">
        <rect x="4" y="4" width="352" height="104" rx="6" fill="var(--bg-1)" stroke="var(--border)"/>
        <rect x="14" y="18" width="96" height="44" rx="5" fill="var(--review-bg)" stroke="var(--review-border)"/>
        <text x="62" y="37" text-anchor="middle" font-size="10" font-weight="700" fill="var(--review)">House Identity</text>
        <text x="62" y="51" text-anchor="middle" font-size="9" fill="var(--text-1)">p_identity (UPRN/SV)</text>
        <text x="121" y="44" text-anchor="middle" font-size="13" font-weight="800" fill="var(--text-1)">×</text>
        <rect x="132" y="18" width="102" height="44" rx="5" fill="var(--priority-bg)" stroke="var(--priority-border)"/>
        <text x="183" y="37" text-anchor="middle" font-size="10" font-weight="700" fill="var(--priority)">Breach &amp; Portfolio</text>
        <text x="183" y="51" text-anchor="middle" font-size="9" fill="var(--text-1)">p_breach (prior can only lower)</text>
        <text x="245" y="44" text-anchor="middle" font-size="13" font-weight="800" fill="var(--text-1)">×</text>
        <rect x="256" y="18" width="88" height="44" rx="5" fill="var(--ok-bg)" stroke="var(--ok-border)"/>
        <text x="300" y="37" text-anchor="middle" font-size="10" font-weight="700" fill="var(--ok)">Freshness</text>
        <text x="300" y="51" text-anchor="middle" font-size="9" fill="var(--text-1)">180-day decay gate</text>
        <text x="16" y="90" font-size="9.5" fill="var(--text-1)">Only High Priority &amp; Likely Illegal leads pass this gate onto the public site.</text>
      </svg>
    `;

    const svgSv = `
      <svg viewBox="0 0 360 112" style="width:100%;height:auto;" aria-hidden="true">
        <rect x="4" y="4" width="352" height="104" rx="6" fill="var(--bg-1)" stroke="var(--border)"/>
        <rect x="14" y="18" width="96" height="44" rx="5" fill="var(--accent-soft)" stroke="var(--accent-border)"/>
        <text x="62" y="37" text-anchor="middle" font-size="10" font-weight="700" fill="var(--accent)">OpenRent Photo</text>
        <text x="62" y="51" text-anchor="middle" font-size="9" fill="var(--text-1)">CLIP exterior check</text>
        <path d="M114 40 L132 40" stroke="var(--ok)" stroke-width="2"/>
        <rect x="136" y="18" width="98" height="44" rx="5" fill="var(--ok-bg)" stroke="var(--ok-border)"/>
        <text x="185" y="37" text-anchor="middle" font-size="10" font-weight="700" fill="var(--ok)">Target Street View</text>
        <text x="185" y="51" text-anchor="middle" font-size="9" fill="var(--text-1)">Camera ray + DINOv2</text>
        <text x="245" y="43" text-anchor="middle" font-size="10" font-weight="700" fill="var(--text-2)">vs</text>
        <rect x="256" y="18" width="88" height="44" rx="5" fill="var(--muted-bg)" stroke="var(--muted-border)"/>
        <text x="300" y="37" text-anchor="middle" font-size="10" font-weight="700" fill="var(--text-1)">Neighbour</text>
        <text x="300" y="51" text-anchor="middle" font-size="9" fill="var(--text-2)">Contrast control</text>
        <text x="16" y="90" font-size="9.5" fill="var(--text-1)">Wrong doors matched to a different house are cleared automatically.</text>
      </svg>
    `;

    const frameHouse = (x, label, share, ok) => {
      const c = ok ? "var(--illegal)" : "var(--ok)";
      const bg = ok ? "var(--illegal-bg)" : "var(--ok-bg)";
      return `
        <polygon points="${x + 30},20 ${x + 56},40 ${x + 4},40" fill="${bg}" stroke="${c}" stroke-width="1.5"/>
        <rect x="${x + 9}" y="40" width="42" height="30" fill="${bg}" stroke="${c}" stroke-width="1.5"/>
        <text x="${x + 30}" y="60" text-anchor="middle" font-size="10" font-weight="800" fill="${c}">${share}</text>
        <text x="${x + 30}" y="84" text-anchor="middle" font-size="9" fill="var(--text-1)">${label}</text>`;
    };
    const svgFrame = `
      <svg viewBox="0 0 360 112" style="width:100%;height:auto;" aria-hidden="true">
        <rect x="4" y="4" width="352" height="104" rx="6" fill="var(--bg-1)" stroke="var(--border)"/>
        <rect x="16" y="12" width="200" height="80" rx="4" fill="none" stroke="var(--accent)" stroke-dasharray="4 3"/>
        <text x="20" y="10" font-size="8.5" fill="var(--accent)" dy="0">advert photo's frame</text>
        ${frameHouse(20, "door 81", "30%", true)}
        ${frameHouse(86, "83 (match)", "41%", true)}
        ${frameHouse(152, "door 85", "29%", false)}
        <text x="226" y="34" font-size="9" fill="var(--text-1)">red: fails the test</text>
        <text x="226" y="48" font-size="9" fill="var(--text-1)">green: could be legal</text>
        <text x="226" y="70" font-size="9.5" font-weight="700" fill="var(--text-0)">share ≈ 71% (capped by fitted rate)</text>
        <text x="16" y="102" font-size="9" fill="var(--text-2)">Illustration: if 85 held a licence, its 29% share would no longer count.</text>
      </svg>
    `;

    return `
      <div class="explainer-diagram-card">
        <h4>1. Street-Wide Check (No False Door Guesses)</h4>
        ${svgStreet}
        <p>When adverts hide the door number, we check every building on the street in the advert's own postcode district. If none could make the listing legal, the finding holds whichever door it is; what's left to doubt is whether the advert names the right street (taken as ${Math.round(fit.pStreet * 100)}% for an advert that gives only the street) and how complete our copy of the register is, and confidence doesn't grow just because the street is long.</p>
        <p>If some could, we don't guess a door. We count the homes that could hold a let of the advertised size (an EPC up to three rooms smaller still counts, and a home with no record counts) and weigh them. Each licensed home counts as several times as likely to be the advert as each unlicensed one, because licensed HMOs are the homes most often let room by room. That weight is fitted from adverts whose house we know (a house number in their photos, or a Street View match): ${fitTxt}. So one licensed house among 30 leaves about a ${oneOf(30)}% chance the advert is an unlicensed one, and one among 5 leaves ${oneOf(5)}%.</p>
        <p>Two more things move it. If a licensed home's licence holder has the advertiser's name, the advert is much more likely to be that home, and the finding drops. And if several separate lets by different landlords are advertised on the street at the same time, they can't all be in the licensed homes: at least the difference must be unlicensed, and no single let's chance of being a legal one can be more than the number of legal homes divided by the number of lets.</p>
        <p>A licensed house counts as a legal option only if the advert fits its licence. A house licensed for four people can't explain an advert for seven bedrooms: if the advert is that house, it is over its licence instead. An advert with fewer rooms than a licence allows still fits it.</p>
      </div>
      <div class="explainer-diagram-card">
        <h4>2. Three-Factor Certainty &amp; Landlord Prior</h4>
        ${svgProb}
        <p>Overall certainty multiplies house identity by rule strength and register freshness.</p>
        <p>A landlord's other homes can only lower a finding, never raise it: a landlord with clean homes elsewhere gets a small benefit of the doubt (a Bayes factor between 0.85 and 1), calculated leave-one-out so the home being scored is excluded from its own prior. Other flagged homes add nothing; each home has to stand on its own evidence.</p>
      </div>
      <div class="explainer-diagram-card">
        <h4>How we know the address</h4>
        <p>We never accuse a landlord on a guessed door. Every property says which of these applies:</p>
        <ul>
          <li><strong>Address doesn't matter:</strong> no building on the street could make the advert legal, so the finding doesn't depend on which house it is. What is left to doubt is whether the advert names the right street and how complete our register copy is.</li>
          <li><strong>Few legal options:</strong> some homes could make it legal, but weighed against all the homes that could hold the let, the chance it's an illegal one is still high (85%+).</li>
          <li><strong>Address locked by Street View:</strong> the advert's photo matches one house clearly better than its neighbours, so it can be checked directly.</li>
          <li><strong>Address from house number:</strong> the advert's own photos show a house number that fits a door on the advertised street. Street View of that door only has to not contradict the photo (at least 55% similar, and no more than 15 points behind a neighbour), because look-alike terraces often can't be told apart by photo.</li>
          <li>Either way, the photo can also take in the houses next door, so a finding keeps full confidence only if those neighbours fail the same test (see card 4).</li>
          <li><strong>Other evidence:</strong> the house number is in the advert, or an EPC record matches. Findings about the advert itself don't need an address.</li>
          <li><strong>Not settled:</strong> otherwise, address-dependent findings carry reduced confidence until Street View settles them.</li>
        </ul>
      </div>
      <div class="explainer-diagram-card">
        <h4>Which numbers are checked, and which are set by hand</h4>
        <p><strong>Fitted from real outcomes:</strong> how much likelier a licensed home is to be the advert (from adverts whose house is known); how often a street-only advert names the right street (measured from human-labelled adverts); the 28% mixed-street cap; how often a map pin falls on the right house; how closely Street View similarity tracks the right house (a blind test); and how complete each council's register copy is (against the council's own returns).</p>
        <p><strong>Set by hand, not yet checked against outcomes:</strong> the "rule broken" score for each kind of evidence in the advert (92% for a room let in a shared house; 85% for two separate signs of sharing, or three for a whole-house let; 65% for one sign, or 55% for a whole-house let), which is why the chart of findings shows horizontal bands; and the weight given to a licence holder with the advertiser's name.</p>
        <p>The About page's test cards include one that sets our right-house scores against what Street View found. Until its agreement rate clearly rises with the score, treat a street-level alert as a strong lead for the council to check against its live register, not as proof about a particular door. When councils or reviewers report outcomes, the hand-set values will be refitted from them.</p>
      </div>
      <div class="explainer-diagram-card">
        <h4>3. Street View &amp; Vision Confirmation</h4>
        ${svgSv}
        <p>Street View settles the remaining cases, where some houses on a street are licensed and the advert doesn't say which one it is. Camera rays and CLIP + DINOv2 compare the advert's photo of the outside with the candidate door and a neighbouring house. If the match is a different house that isn't licensed, the finding stands; if it lands on a compliant house, the listing is cleared.</p>
        <p>Where a house number can be read in the advert's own photos (on a door, plaque or bin) and fits a door on the advertised street, that door is used for the register and EPC checks. The map pin never identifies a house on its own: it only directs where Street View looks first.</p>
      </div>
      <div class="explainer-diagram-card">
        <h4>4. Which house in the photo is let</h4>
        ${svgFrame}
        <ul class="report-bullets">
          <li><strong>Why neighbouring houses matter:</strong> An exterior photo often includes the house next door (for example, a terraced pair or semi). Each adjacent building along the same side of the road gets a probability share based on how closely its Street View image matches the advert.</li>
          <li><strong>How each house gets a share:</strong> Findings keep full weight only across the shares of houses they apply to—such as neighbours with no council licence, or Band F/G energy certificates. If a neighbour could make the let legal, certainty drops by that neighbour's share.</li>
          <li><strong>When Street View cannot pick a single door:</strong> Across look-alike terraces, each viewed house is weighted by visual match and re-checked against the council register by door number and UPRN.</li>
        </ul>
        <p class="method-formula">house certainty = chance the let is in the frame × total share of the houses the finding holds for</p>
        <details class="method-breakdown">
          <summary>Technical details: address points &amp; terrace scoring</summary>
          <div class="method-breakdown-body">
            <p>On hand-checked adverts, image matching puts the right house first about half the time on look-alike terraces, so confirmed matches still include the next-door houses in the frame. Next-door houses are located from Ordnance Survey address points (OS Open UPRN), whether or not they have an EPC. An unnumbered building without an EPC is named only when numbering leaves no doubt (e.g., one building between 67 and 71); otherwise it stays unnamed and is treated in the landlord's favour unless a register UPRN matches.</p>
            <p>A house number read in the advert confirms which houses are in the frame without altering their shares, and a neighbour with no Street View view receives the same share as the matched house. When no single door stands out, houses not viewed by Street View keep their prior estimate, and anything short of a single-house match is capped at 90%.</p>
          </div>
        </details>
      </div>
    `;
  }

  // Theme initialization — preserve original light civic theme by default
  const themeBtn = document.getElementById("btn-theme");
  function applyTheme(theme) {
    if (theme === "dark") {
      document.documentElement.setAttribute("data-theme", "dark");
      themeBtn.textContent = "☀";
      themeBtn.setAttribute("aria-label", "Switch to light theme");
      themeBtn.title = "Switch to light theme";
    } else {
      document.documentElement.removeAttribute("data-theme");
      themeBtn.textContent = "☾";
      themeBtn.setAttribute("aria-label", "Switch to dark theme");
      themeBtn.title = "Switch to dark theme";
    }
    try { localStorage.setItem(THEME_KEY, theme); } catch {}
  }
  applyTheme((() => {
    try { return localStorage.getItem(THEME_KEY) || "light"; } catch { return "light"; }
  })());
  themeBtn.addEventListener("click", () => {
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    applyTheme(isDark ? "light" : "dark");
  });

  // Step-through Tutorial Splash Screen (Landsat-style, clean vector graphics)
  const TUTORIAL_SLIDES_BASE = [
    {
      title: "Welcome to Landlord Radar",
      lead: "Inspect High Priority and Likely Illegal shared rentals flagged across England and Wales using public council registers, energy certificates, and Street View.",
      graphic: `
        <div class="tut-schematic-row">
          <div><strong>LANDLORD RADAR</strong><div class="card-sub">Public Register, EPC &amp; Street View Audit</div></div>
          <div style="display:flex;gap:5px;flex-wrap:wrap;">
            <span class="verdict-badge verdict-likely_illegal">Likely Illegal</span>
            <span class="verdict-badge verdict-high_priority">High Priority</span>
            <span class="chip sv-confirmed">✓ Street View matched</span>
          </div>
        </div>`,
      items: [
        ["Whole-street licence check", "Every building on the advertised street is checked against the council HMO register, so no single door number has to be guessed."],
        ["Energy certificate cross-check", "Official EPC records are compared with the advert for band F/G cold homes and bedroom counts that exceed the certified layout."],
        ["Street View frontage matching", "Where the advert shows the outside of the house, image matching compares it with Street View of the target door and a neighbouring control house."],
        ["Two probabilities per finding", "Each finding says how sure we are it's the right house and how sure we are a rule is broken if it is. Only High Priority and Likely Illegal listings are shown; the About page says which numbers have been checked against outcomes and which are still set by hand."],
        ["Anonymous landlord aliases", "Landlord names are replaced with consistent anonymous aliases (such as altruistic-hat), so repeat operators can be traced without being named."],
      ],
    },
    {
      title: "1. Browse & Filter Alerts",
      lead: "Filter between Likely Illegal, High Priority, homes matched on Street View, specific councils, or your Saved shortlist.",
      graphic: `
        <div class="tut-schematic-row">
          <span class="verdict-badge verdict-likely_illegal">Likely Illegal</span>
          <span class="verdict-badge verdict-high_priority">High Priority</span>
          <span class="chip sv-confirmed">✓ Street View matched</span>
          <span class="chip">Search street, postcode, landlord…</span>
        </div>`,
      items: [
        ["Street View map sightlines", "Green map pins mark homes confirmed on Google Street View; red and amber pins mark Likely Illegal and High Priority alerts. Expand Street View on a property to inspect its camera sightline on the map."],
        ["Saved shortlist", "Star any property to save it locally in your browser under Saved (★)."],
        ["Privacy-safe landlord aliases", "Landlord names on the public site use consistent anonymous aliases (such as altruistic-hat)."],
      ],
    },
    {
      title: "2. How This Was Worked Out",
      lead: "Because OpenRent hides exact door numbers, we check every building on the street first, so a finding doesn't rest on a guessed door.",
      graphic: `
        <div class="street-svg-strip" style="width:100%;">
          <svg viewBox="0 0 420 58" aria-hidden="true">
            ${[0, 1, 2, 3, 4, 5, 6].map((i) => {
              const x = 14 + i * 56;
              return `
                <polygon points="${x + 18},4 ${x + 34},16 ${x + 2},16" fill="var(--illegal-bg)" stroke="var(--illegal)" stroke-width="1.5"/>
                <rect x="${x + 5}" y="16" width="26" height="20" fill="var(--illegal-bg)" stroke="var(--illegal)" stroke-width="1.5"/>
                <text x="${x + 18}" y="30" text-anchor="middle" font-size="11" font-weight="800" fill="var(--illegal)">✕</text>
              `;
            }).join("")}
            <line x1="10" y1="48" x2="410" y2="48" stroke="var(--border-strong)" stroke-dasharray="4 3"/>
          </svg>
          <div class="street-svg-caption">If no house on the street holds a licence that could cover the let, the finding holds whichever door it is, without guessing a house number (provided the advert names the right street and our register copy is complete).</div>
        </div>`,
      items: [
        ["Street-wide false-accusation safeguard", "If a house on the street could make the advert legal, confidence drops by how likely the advert is to be that house: licensed homes count several times as likely as the others, and a licence held in the advertiser's own name counts far more. Street View or a house number in the photos settles it."],
        ["How we know the address", "Each property says how its address is known: confirmed by Street View or an EPC record, implied because every building on the street fails the same test, or not yet settled (shown with reduced confidence)."],
        ["One home at a time", "Each home stands on its own evidence. A landlord's other homes can only lower a finding (clean homes elsewhere give a little benefit of the doubt), never raise it."],
      ],
    },
    {
      title: "3. Check Dates & Verify Yourself",
      lead: "Licensing changes over time — always check the date an alert was made and verify against live official records.",
      graphic: `
        <div class="tut-schematic-row">
          <span class="chip aging">Classified: __AUDIT_DATE__</span>
          <span class="chip fresh">OpenRent ↗</span>
          <span class="chip fresh">Official EPC ↗</span>
          <span class="chip fresh">HMO Register ↗</span>
        </div>`,
      items: [
        ["Decision & evidence dates", "Every property states the exact date it was classified alongside the council register export date."],
        ["Elapsed-time caveat", "If days have passed since the snapshot date, a landlord may have gained a licence or EPC exemption since."],
        ["Check it yourself", "Direct links open OpenRent, GOV.UK EPC records, PRS Exemptions, Google Street View, and the council HMO register."],
      ],
    },
  ];

  const FEATURE_REPEAT_LANDLORDS_MIN = 50;
  function isRepeatLandlordsEnabled() {
    const list = ((state.data && state.data.landlords) || []).filter((l) => Number(l.n_properties || 0) >= 2);
    const statCount = Number((state.data && state.data.stats && state.data.stats.repeat_landlords) || 0);
    return Math.max(list.length, statCount) >= FEATURE_REPEAT_LANDLORDS_MIN;
  }
  function applyFeatureFlags() {
    const enabled = isRepeatLandlordsEnabled();
    const tab = document.querySelector('.nav-tab[data-view="landlords"]');
    if (tab) tab.classList.toggle("hidden", !enabled);
    if (!enabled && state.view === "landlords") switchView("properties");
  }

  function getTutorialSlides() {
    const repeatOn = isRepeatLandlordsEnabled();
    const auditIso = (state.data && state.data.stats && state.data.stats.calibration_summary && state.data.stats.calibration_summary.audit_date)
      || (state.data && state.data.generated_at) || "";
    const auditLabel = auditIso ? fmtDate(auditIso) : "latest check";
    const baseSlides = TUTORIAL_SLIDES_BASE.map((sl) => (
      sl.graphic && sl.graphic.includes("__AUDIT_DATE__")
        ? { ...sl, graphic: sl.graphic.replace("__AUDIT_DATE__", esc(auditLabel)) }
        : sl
    ));
    return [
      ...baseSlides,
      repeatOn
        ? {
            title: "4. Repeat Landlords & Council Coverage",
            lead: "Spot anonymised operators running multiple flagged homes and inspect register freshness across all 318 housing authorities in England & Wales.",
            graphic: `
              <div class="tut-schematic-row">
                <span class="chip purple">Multi-Property Landlords</span>
                <span class="chip fresh">318 E&amp;W Authorities</span>
                <span class="chip aging">180-Day Freshness Limit</span>
              </div>`,
            items: [
              ["Repeat Landlords tab", "Find anonymised landlord aliases linked to 2+ Likely Illegal or High Priority homes and trace them on the map."],
              ["Council Registers tab", "See every indexed council HMO register, its live snapshot age, and national coverage weighted by expected HMOs across 318 authorities."],
              ["Right of reply & corrections", "Landlords, agents, or officers can report a valid licence reference or correction from any property view."],
            ],
          }
        : {
            title: "4. Council Coverage & About",
            lead: "Check council register freshness, national HMO coverage, and how findings are verified.",
            graphic: `
              <div class="tut-schematic-row">
                <span class="chip fresh">318 E&amp;W Authorities</span>
                <span class="chip aging">180-Day Freshness Limit</span>
                <span class="chip fresh">Verified Public Sources</span>
              </div>`,
            items: [
              ["Council Registers tab", "See every indexed council HMO register, its live snapshot age, and national coverage weighted by expected HMOs across 318 authorities."],
              ["About tab", "See the scale and cost of unlicensed HMOs, guidance for councils, and the screening checks behind every alert."],
              ["Right of reply & corrections", "Landlords, agents, or officers can report a valid licence reference or correction from any property view."],
            ],
          },
    ];
  }

  function getModalFocusables(modalEl) {
    return Array.from(modalEl.querySelectorAll(
      'a[href], button:not([disabled]), textarea:not([disabled]), input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])'
    )).filter((el) => el.offsetParent !== null);
  }
  const MODAL_RETURN_FOCUS = new WeakMap();
  function openModal(id) {
    const el = document.getElementById(id);
    if (!el) return;
    if (document.activeElement instanceof HTMLElement) {
      MODAL_RETURN_FOCUS.set(el, document.activeElement);
    }
    el.classList.add("open");
    const focusables = getModalFocusables(el);
    if (focusables.length) focusables[0].focus();
  }
  function closeModal(id) {
    const el = document.getElementById(id);
    if (!el || !el.classList.contains("open")) return;
    el.classList.remove("open");
    const prev = MODAL_RETURN_FOCUS.get(el);
    if (prev && typeof prev.focus === "function") prev.focus();
  }
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Tab") return;
    const openEl = Array.from(document.querySelectorAll(".modal-backdrop.open")).pop();
    if (!openEl) return;
    const focusables = getModalFocusables(openEl);
    if (!focusables.length) return;
    const first = focusables[0];
    const last = focusables[focusables.length - 1];
    if (e.shiftKey && document.activeElement === first) {
      e.preventDefault();
      last.focus();
    } else if (!e.shiftKey && document.activeElement === last) {
      e.preventDefault();
      first.focus();
    }
  });

  function renderTutorialStep() {
    const slides = getTutorialSlides();
    const slide = slides[state.tutStep];
    document.getElementById("tut-title").textContent = slide.title;
    document.getElementById("tut-lead").textContent = slide.lead;
    document.getElementById("tut-graphic").innerHTML = slide.graphic;
    document.getElementById("tut-items").innerHTML = slide.items
      .map(([lbl, det]) => `<div class="tut-item"><strong>${esc(lbl)}</strong><span>${esc(det)}</span></div>`)
      .join("");
    document.getElementById("tut-counter").textContent = `${state.tutStep + 1} / ${slides.length}`;
    document.getElementById("btn-tut-prev").disabled = state.tutStep === 0;
    const nextBtn = document.getElementById("btn-tut-next");
    nextBtn.textContent = state.tutStep === slides.length - 1 ? "Finish" : "Next ›";
  }

  function openTutorial() {
    state.tutStep = 0;
    renderTutorialStep();
    openModal("modal-tutorial");
  }

  function closeTutorial(persistDismiss) {
    if (persistDismiss) setTutorialDismissed();
    closeModal("modal-tutorial");
  }

  document.getElementById("btn-open-tutorial").addEventListener("click", openTutorial);
  document.getElementById("btn-close-tutorial").addEventListener("click", () => closeTutorial(false));
  document.getElementById("btn-tut-later").addEventListener("click", () => closeTutorial(false));
  document.getElementById("btn-tut-dont-show").addEventListener("click", () => closeTutorial(true));
  document.getElementById("modal-tutorial").addEventListener("click", (e) => {
    if (e.target === e.currentTarget) closeTutorial(false);
  });
  document.getElementById("btn-tut-prev").addEventListener("click", () => {
    if (state.tutStep > 0) {
      state.tutStep -= 1;
      renderTutorialStep();
    }
  });
  document.getElementById("btn-tut-next").addEventListener("click", () => {
    const slides = getTutorialSlides();
    if (state.tutStep >= slides.length - 1) {
      closeTutorial(true);
    } else {
      state.tutStep += 1;
      renderTutorialStep();
    }
  });
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeModal("modal-lightbox");
      closeModal("modal-method");
      closeModal("modal-report");
      closeModal("modal-scatter");
      closeModal("modal-register");
      closeTutorial(false);
      return;
    }
    const tutOpen = document.getElementById("modal-tutorial").classList.contains("open");
    if (!tutOpen) return;
    if (e.key === "ArrowRight" && state.tutStep < getTutorialSlides().length - 1) {
      state.tutStep += 1;
      renderTutorialStep();
    } else if (e.key === "ArrowLeft" && state.tutStep > 0) {
      state.tutStep -= 1;
      renderTutorialStep();
    }
  });

  // Map setup — original OpenStreetMap tiles + uncertainty halo + Street View sightline layers
  const map = L.map("map", { zoomControl: true }).setView([53.1, -1.7], 6);
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19,
    attribution: "&copy; OpenStreetMap contributors",
  }).addTo(map);

  const haloLayer = L.layerGroup().addTo(map);
  const markerLayer = L.layerGroup().addTo(map);
  const arcLayer = L.layerGroup().addTo(map);
  const svRayLayer = L.layerGroup().addTo(map);
  let markerById = {};

  // Street View camera sightline: only for the selected property, and only
  // while its Street View section in the dossier is expanded.
  function syncSvRay() {
    svRayLayer.clearLayers();
    const rayLeg = document.getElementById("leg-item-ray");
    const hideRayLeg = () => { if (rayLeg) rayLeg.classList.add("hidden"); };
    if (!state.selectedId || !markerById[state.selectedId]) { hideRayLeg(); return; }
    const details = document.querySelector("#dossier-panel .sv-section-card");
    if (!details || !details.open) { hideRayLeg(); return; }
    const p = ((state.data && state.data.properties) || []).find((x) => x.listing_id === state.selectedId);
    const sv = p && p.sv_verification;
    if (!sv) { hideRayLeg(); return; }
    const svLat = sv.openrent_sv_lat != null ? sv.openrent_sv_lat : sv.sv_lat;
    const svLng = sv.openrent_sv_lng != null ? sv.openrent_sv_lng : sv.sv_lng;
    const svHeading = sv.openrent_sv_heading != null ? sv.openrent_sv_heading : sv.sv_heading;
    if (svLat == null || svLng == null || svHeading == null) { hideRayLeg(); return; }
    const hdgRad = (svHeading * Math.PI) / 180.0;
    const rayLenDeg = 0.00024;
    const endLat = svLat + Math.cos(hdgRad) * rayLenDeg;
    const endLng = svLng + (Math.sin(hdgRad) * rayLenDeg) / Math.cos((svLat * Math.PI) / 180.0);
    L.polyline([[svLat, svLng], [endLat, endLng]], { color: "#047857", weight: 3.2, opacity: 0.9 })
      .bindTooltip(`Street View Camera Angle (${Math.round(svHeading)}° → ${sv.sv_reverse_address || "Target"})`, { sticky: true })
      .addTo(svRayLayer);
    if (rayLeg) rayLeg.classList.remove("hidden");
  }

  // `ignoreSv` leaves out the two Street View toggles, so their counts can say how many
  // of the properties the other filters show each toggle would keep.
  function getFilteredProperties({ ignoreSv = false, sorted = true } = {}) {
    const props = (state.data && state.data.properties) || [];
    const q = normalizeSearchQuery(state.search);

    const filtered = props.filter((p) => {
      if (state.tier !== "ALL" && p.verdict_tier !== state.tier) return false;
      if (state.council !== "ALL" && p.council !== state.council) return false;
      if (state.rule !== "ALL") {
        const hasActiveRule = (p.calibrated_flags || []).some(
          (f) => f.kind === state.rule && f.status !== "paused" && (f.p_joint || 0) > 0
        );
        if (!hasActiveRule) return false;
      }
      if (!ignoreSv && state.svOnly && !isSvMatched(p)) return false;
      if (!ignoreSv && state.svCheckedOnly && !svWasCompared(p)) return false;
      if (state.savedOnly && !state.savedSet.has(p.listing_id)) return false;
      if (q) {
        const svAddr = p.sv_refutation_fixed ? "" : ((p.sv_verification && p.sv_verification.sv_reverse_address) || "");
        const hay = `${p.address} ${p.determined_address || ""} ${p.full_postcode || ""} ${p.determined_postcode || ""} ${svAddr} ${p.agent_name} ${p.council} ${p.listing_id}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
    if (!sorted) return filtered;

    filtered.sort((a, b) => {
      if (state.sortBy === "sv_first") {
        const rank = (x) => isSvConfirmed(x) ? 3 : (hasSvComparePhotos(x) ? 2 : (svWasCompared(x) ? 1 : 0));
        const sa = rank(a);
        const sb = rank(b);
        if (sa !== sb) return sb - sa;
        const simA = (a.sv_verification && a.sv_verification.target_similarity) || 0;
        const simB = (b.sv_verification && b.sv_verification.target_similarity) || 0;
        if (simA !== simB) return simB - simA;
      } else if (state.sortBy === "freshest") {
        const ageA = a.register_age_days == null ? 9999 : a.register_age_days;
        const ageB = b.register_age_days == null ? 9999 : b.register_age_days;
        if (ageA !== ageB) return ageA - ageB;
      } else if (state.sortBy === "rent_desc") {
        return (b.rent_pcm || 0) - (a.rent_pcm || 0);
      } else if (state.sortBy === "bedrooms_desc") {
        return (b.bedrooms || 0) - (a.bedrooms || 0);
      } else if (state.sortBy === "portfolio_desc") {
        const byAgent = state.portfolioCounts || {};
        const diff = (byAgent[b.agent_name] || 1) - (byAgent[a.agent_name] || 1);
        if (diff !== 0) return diff;
      }
      const tierDiff = (TIER_ORDER[b.verdict_tier] || 0) - (TIER_ORDER[a.verdict_tier] || 0);
      if (tierDiff !== 0) return tierDiff;
      if ((b.p_statutory || 0) !== (a.p_statutory || 0)) return (b.p_statutory || 0) - (a.p_statutory || 0);
      return (b.p_calibrated || 0) - (a.p_calibrated || 0);
    });

    return filtered;
  }

  function renderTierCounts() {
    const props = (state.data && state.data.properties) || [];
    const counts = { likely_illegal: 0, high_priority: 0 };
    props.forEach((p) => {
      counts[p.verdict_tier] = (counts[p.verdict_tier] || 0) + 1;
    });
    document.getElementById("cnt-all").textContent = props.length;
    const scanned = ((state.data && state.data.stats) || {}).total_listings_audited;
    document.getElementById("cnt-scanned").textContent = scanned ? Number(scanned).toLocaleString("en-GB") : "–";
    // Everything the rules flagged, published or not: the listed alerts plus those held
    // back as low confidence or ruled out by Street View.
    const st = (state.data && state.data.stats) || {};
    const heldBack = state.data && state.data.held_back;
    const heldCount = heldBack
      ? heldBack.length
      : (st.excluded_low_or_refuted != null ? Number(st.excluded_low_or_refuted) : null);
    document.getElementById("cnt-flagged").textContent = heldCount != null ? heldCount.toLocaleString("en-GB") : "–";
    document.getElementById("cnt-illegal").textContent = (counts.likely_illegal || 0);
    document.getElementById("cnt-priority").textContent = counts.high_priority || 0;
  }

  // The toggle counts follow the tier, council, rule, search and saved filters, so
  // "Confirmed house (n)" is how many the list will show when it's ticked.
  function renderSvToggleCounts() {
    const flagged = state.tier === "flagged";
    const shown = flagged ? getHeldBack({ ignoreSv: true }) : getFilteredProperties({ ignoreSv: true, sorted: false });
    const confirmed = flagged ? isSvConfirmed : isSvMatched;
    const checked = flagged ? svCheckRan : svWasCompared;
    const svLbl = document.getElementById("lbl-sv-only");
    if (svLbl) svLbl.textContent = `Confirmed house (${shown.filter(confirmed).length})`;
    const svChkLbl = document.getElementById("lbl-sv-checked");
    if (svChkLbl) svChkLbl.textContent = `Street View checked (${shown.filter(checked).length})`;
  }

  // A held-back property counts as Street View checked when any check finished, with or
  // without a photo comparison (many adverts have no outside photo to compare).
  function svCheckRan(h) {
    const s = h && h.sv_verification && h.sv_verification.status;
    return Boolean(s && s !== "error");
  }

  function renderFreshnessPill() {
    const auditIso = (state.data && state.data.stats && state.data.stats.calibration_summary && state.data.stats.calibration_summary.audit_date) || (state.data && state.data.generated_at) || null;
    if (!auditIso) return;
    const activeCount = (state.data && state.data.properties && state.data.properties.length) || 0;
    const pill = document.getElementById("audit-freshness-pill");
    const shortDate = new Date(String(auditIso).slice(0, 10) + "T00:00:00Z").toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" });
    pill.textContent = `${activeCount} alerts · Updated ${shortDate}`;
  }

  function updateMobileFilterBadge() {
    const btn = document.getElementById("btn-toggle-filters");
    if (!btn) return;
    let active = 0;
    if (state.council !== "ALL") active += 1;
    if (state.rule !== "ALL") active += 1;
    if (state.svOnly) active += 1;
    if (state.svCheckedOnly) active += 1;
    if (state.savedOnly && state.tier !== "flagged") active += 1;
    if (state.sortBy !== "illegal_first") active += 1;
    btn.textContent = active ? `Filters (${active})` : "Filters";
    btn.classList.toggle("active", active > 0);
  }

  function buildSearchStatusHtml(rawQuery) {
    const raw = String(rawQuery || "").trim();
    const q = normalizeSearchQuery(raw);
    if (!q || !state.data) return "";

    // State 2: Check held-back (flagged, not published as alerts)
    const heldMatches = (state.data.held_back || []).filter((h) =>
      `${h.address} ${h.council} ${h.postcode_outward} ${h.agent_name} ${h.listing_id}`.toLowerCase().includes(q)
    );
    if (heldMatches.length) {
      const first = heldMatches[0];
      const [reasonLabel] = HELD_BACK_REASONS[first.reason] || ["Held back"];
      return `
        <div class="lookup-status-card">
          <div><strong>Found in Flagged (Held Back):</strong> ${heldMatches.length === 1
            ? `${esc(first.address)} (${esc(first.council || "")}) was flagged but not published as an alert (${esc(reasonLabel.toLowerCase())}).`
            : `${heldMatches.length} listings matching “${esc(raw)}” were flagged but held back from public alerts.`}</div>
          <div class="lookup-status-actions">
            <button type="button" class="btn btn-sm primary" onclick="window.__openHeldBackFromSearch(${jsArg(first.listing_id)})">Inspect why it was held back →</button>
            <button type="button" class="btn btn-sm" onclick="window.__resetAllFilters()">Reset filters</button>
          </div>
        </div>`;
    }

    // State 3: Check indexed councils
    const regs = state.data.registers || [];
    const matchedReg = regs.find((r) => r.council && r.council.toLowerCase().includes(q));
    if (matchedReg) {
      const stale = daysBetween(matchedReg.snapshot_date) > 180;
      return `
        <div class="lookup-status-card status-clear">
          <div><strong>No active alerts in ${esc(matchedReg.council)}.</strong> Our copy of ${esc(matchedReg.council)}’s HMO register is dated ${esc(fmtDate(matchedReg.snapshot_date))}${stale ? " (currently paused — over 180 days old)" : ""}.</div>
          <div class="lookup-status-actions">
            ${matchedReg.table_path ? `<button type="button" class="btn btn-sm" onclick="window.__openRegister(${jsArg(matchedReg.council)}, '')">Browse our register copy</button>` : ""}
            ${safeHttpUrl(matchedReg.register_url) ? `<a class="btn btn-sm" href="${esc(safeHttpUrl(matchedReg.register_url))}" target="_blank" rel="noopener">Live council register ↗</a>` : ""}
            <button type="button" class="btn btn-sm" onclick="window.__resetAllFilters()">Reset filters</button>
          </div>
        </div>`;
    }

    // State 4: Check unindexed councils
    const cov = (state.data.stats && state.data.stats.authority_coverage) || {};
    const unindexed = (cov.unindexed_councils_in_audit || []).find((c) => String(c).toLowerCase().includes(q));
    if (unindexed) {
      return `
        <div class="lookup-status-card status-unindexed">
          <div><strong>${esc(unindexed)} is not yet indexed.</strong> We currently index ${cov.indexed_councils || regs.length} of ${cov.total_ew_authorities || 318} councils in England &amp; Wales, so adverts in ${esc(unindexed)} cannot be checked against an HMO register yet.</div>
          <div class="lookup-status-actions">
            <button type="button" class="btn btn-sm" onclick="window.__jumpToCouncils()">View council coverage →</button>
            <button type="button" class="btn btn-sm" onclick="window.__resetAllFilters()">Reset filters</button>
          </div>
        </div>`;
    }

    return `
      <div class="lookup-status-card">
        <div><strong>No active alert found for “${esc(raw)}”.</strong> Either this listing had no high-confidence issue in our latest run, or its council is not among the ${cov.indexed_councils || regs.length} of ${cov.total_ew_authorities || 318} councils currently indexed.</div>
        <div class="lookup-status-actions">
          <button type="button" class="btn btn-sm" onclick="window.__jumpToCouncils()">Check if your council is indexed →</button>
          <button type="button" class="btn btn-sm" onclick="window.__resetAllFilters()">Reset filters</button>
        </div>
      </div>`;
  }

  const HELD_BACK_REASONS = {
    low_confidence: ["Low confidence", "Available records do not provide enough evidence to publish this as an alert."],
    refuted: ["Suggested house ruled out", "Street View did not match the suggested address, so checks tied to that house were set aside."],
    duplicate: ["Duplicate advert", "This listing duplicates another advert for the same home."],
  };

  function flaggedStatusLabel(h) {
    if ((Number(h.p_calibrated) || 0) > 0) {
      return `Estimated breach likelihood: ${pct(h.p_calibrated)} (below alert threshold)`;
    }
    if (h.reason === "refuted") return "Not scored · suggested house ruled out";
    if (h.reason === "duplicate") return "Not scored · duplicate advert";
    if ((h.calibrated_flags || []).some((f) => f.status === "paused")) {
      return "Not scored · register unavailable or out of date";
    }
    return "Not scored · insufficient validation data";
  }

  // Flagged properties that aren't alerts. Published lean (no photos or evidence), so they
  // get a plain list and grey pins rather than a dossier.
  function getHeldBack({ ignoreSv = false } = {}) {
    const q = normalizeSearchQuery(state.search);
    return ((state.data && state.data.held_back) || []).filter((h) => {
      if (state.council !== "ALL" && h.council !== state.council) return false;
      if (!ignoreSv && state.svOnly && !isSvConfirmed(h)) return false;
      if (!ignoreSv && state.svCheckedOnly && !svCheckRan(h)) return false;
      if (state.rule !== "ALL" && !(h.findings || []).includes(state.rule)) return false;
      if (q && !`${h.address} ${h.council} ${h.postcode_outward} ${h.agent_name} ${h.listing_id}`.toLowerCase().includes(q)) return false;
      return true;
    }).sort((a, b) => {
      if (state.sortBy === "sv_first") {
        const ra = isSvConfirmed(a) ? 2 : (svCheckRan(a) ? 1 : 0);
        const rb = isSvConfirmed(b) ? 2 : (svCheckRan(b) ? 1 : 0);
        if (ra !== rb) return rb - ra;
      } else if (state.sortBy === "freshest") {
        const ageA = a.register_snapshot_date ? (daysBetween(a.register_snapshot_date) ?? 9999) : 9999;
        const ageB = b.register_snapshot_date ? (daysBetween(b.register_snapshot_date) ?? 9999) : 9999;
        if (ageA !== ageB) return ageA - ageB;
      } else if (state.sortBy === "rent_desc") {
        return (b.rent_pcm || 0) - (a.rent_pcm || 0);
      } else if (state.sortBy === "bedrooms_desc") {
        return (b.bedrooms || 0) - (a.bedrooms || 0);
      }
      return (b.p_calibrated || 0) - (a.p_calibrated || 0);
    });
  }

  function renderHeldBackView() {
    const list = getHeldBack();
    const alerts = (state.data && state.data.properties) || [];
    document.getElementById("filtered-count").textContent =
      `${list.length.toLocaleString("en-GB")} flagged ${list.length === 1 ? "listing" : "listings"} (not alerts)${alerts.length ? ` · ${alerts.length} active alerts under All Alerts` : ""}`;
    const listEl = document.getElementById("property-list");
    listEl.innerHTML = "";
    haloLayer.clearLayers();
    markerLayer.clearLayers();
    arcLayer.clearLayers();
    svRayLayer.clearLayers();
    markerById = {};
    if (!list.length) {
      listEl.innerHTML = `<div class="loading-state">No flagged properties match your current filters.</div>`;
      if (!state.heldBackPanel) {
        const panel = document.getElementById("dossier-panel");
        if (panel) panel.innerHTML = `<div class="loading-state">No flagged properties match your current filters.</div>`;
      }
      return;
    }
    if (!state.heldBackPanel) {
      const panel = document.getElementById("dossier-panel");
      if (panel) panel.innerHTML = `<div class="loading-state">Select a flagged property to inspect why it was not published as an alert.</div>`;
    }
    const catalog = (state.data && state.data.rule_catalog) || {};
    const findingChips = (h) => (h.findings || []).map((k) => `<span class="chip missing">${esc((catalog[k] && catalog[k].label) || k)}</span>`).join("");
    const note = document.createElement("div");
    note.className = "card-sub held-back-note";
    note.textContent = "These listings triggered an initial check but were not published as alerts because the evidence was inconclusive, ruled out, or duplicated.";
    const frag = document.createDocumentFragment();
    frag.appendChild(note);
    list.forEach((h) => {
      const [reasonLabel, reasonText] = HELD_BACK_REASONS[h.reason] || ["Flagged", ""];
      const safeHUrl = safeHttpUrl(h.url);
      const hasScore = (Number(h.p_calibrated) || 0) > 0;
      const popup = `<div style="font-size:12px;line-height:1.4;">
          <strong>${esc(h.address)}</strong><br>
          <span>${esc(reasonLabel)}${hasScore ? ` · Estimated breach likelihood: ${pct(h.p_calibrated)}` : ""} · ${esc(h.council || "")}</span><br>
          ${safeHUrl ? `<a href="${esc(safeHUrl)}" target="_blank" rel="noopener">OpenRent advert ↗</a>` : ""}
        </div>`;
      let marker = null;
      if (h.lat != null && h.lng != null) {
        marker = L.circleMarker([h.lat, h.lng], {
          radius: 4.5, color: "#ffffff", weight: 1, fillColor: "#64748b", fillOpacity: 0.85,
        }).addTo(markerLayer).bindPopup(popup);
        markerById[h.listing_id] = marker;
      }
      const card = document.createElement("div");
      card.className = "prop-card held-back";
      card.dataset.id = h.listing_id;
      card.tabIndex = 0;
      card.setAttribute("role", "button");
      card.setAttribute("aria-label", `Inspect flagged property at ${h.address || h.listing_id}`);
      const heldTip = `${reasonText}${hasScore ? ` Estimated breach likelihood: ${pct(h.p_calibrated)} (below alert threshold).` : ""}`;
      card.innerHTML = `
        <div class="card-top">
          <div>
            <div class="card-title">${esc(h.address)}</div>
            <div class="card-sub">${esc(h.council || "")} · ${esc(h.postcode_outward || "")}</div>
          </div>
          <span class="verdict-badge verdict-held-back" title="${esc(heldTip)}">${esc(reasonLabel)}</span>
        </div>
        <div class="card-facts">
          <span><strong>${h.rent_pcm ? "£" + Math.round(h.rent_pcm) + "/mo" : "Rent N/A"}</strong></span>
          <span>${h.bedrooms ? h.bedrooms + " beds" : "Room let"}</span>
          ${hasScore ? `<span>Est. breach: <strong>${pct(h.p_calibrated)}</strong></span>` : ""}
          <span>Landlord: <strong>${esc(h.agent_name || "")}</strong></span>
          ${safeHUrl ? `<a href="${esc(safeHUrl)}" target="_blank" rel="noopener" onclick="event.stopPropagation()">OpenRent ↗</a>` : ""}
        </div>
        <div class="chips-row">${findingChips(h)}</div>
      `;
      const activateHeldBack = () => {
        listEl.querySelectorAll(".prop-card.selected").forEach((c) => c.classList.remove("selected"));
        card.classList.add("selected");
        showHeldBack(h, reasonLabel, reasonText);
        if (window.innerWidth <= 860) setMobileTab("dossier");
        if (marker && mapIsVisible()) {
          map.setView(marker.getLatLng(), Math.max(map.getZoom(), 16));
          marker.openPopup();
        }
      };
      card.addEventListener("click", activateHeldBack);
      card.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          activateHeldBack();
        }
      });
      frag.appendChild(card);
    });
    listEl.appendChild(frag);
  }

  // The side panel for a held-back property: what it is and why it isn't an alert. No
  // evidence or photos are published for these.
  // The list carries a lean row per property; the full check record is fetched when
  // its panel opens.
  function showHeldBack(h, reasonLabel, reasonText) {
    const panel = document.getElementById("dossier-panel");
    state.heldBackPanel = true;
    state.selectedHeldBack = h.listing_id;
    panel.innerHTML = `<div class="loading-state">Loading ${esc(h.address || "this property")}…</div>`;
    window.LRApi.heldBack(h.listing_id)
      .then((full) => {
        if (state.selectedHeldBack !== h.listing_id) return;  // another one was picked meanwhile
        renderHeldBackSummary({ ...h, ...full }, reasonLabel, reasonText);
      })
      .catch((err) => {
        if (state.selectedHeldBack === h.listing_id) panel.innerHTML = `<div class="loading-state">Couldn't load this property (${esc(err.message)}).</div>`;
      });
  }

  // For a repeat advert, a link to the advert the home is listed under: an alert, or
  // itself on the flagged list.
  function duplicateLinkHtml(h) {
    const id = h.reason === "duplicate" && h.duplicate_of;
    if (!id) return "";
    const alert = ((state.data && state.data.properties) || []).find((x) => x.listing_id === id);
    const held = !alert && ((state.data && state.data.held_back) || []).find((x) => x.listing_id === id);
    const other = alert || held;
    if (!other) return "";
    const kind = alert ? "alert" : "flagged advert";
    return `<a href="#" class="duplicate-link" data-listing="${esc(id)}">See the ${kind} for this home${other.address ? ` (${esc(other.address)})` : ""} →</a> `;
  }

  function setActiveTier(tier) {
    state.tier = tier;
    document.querySelectorAll(".tier-pill").forEach((b) => {
      const on = b.dataset.tier === tier;
      b.classList.toggle("active", on);
      b.setAttribute("aria-pressed", on ? "true" : "false");
    });
    if (state.data) populateSelects();
  }

  function openListing(id) {
    if (((state.data && state.data.properties) || []).some((x) => x.listing_id === id)) {
      if (state.tier === "flagged") setActiveTier("ALL");
      switchView("properties");
      selectProperty(id, true, true);
    } else {
      openHeldBack(id);
    }
  }

  function renderHeldBackSummary(h, reasonLabel, reasonText) {
    const panel = document.getElementById("dossier-panel");
    state.heldBackPanel = true;
    const struck = (h.struck_flags || []).map((f) => `
      <div class="rule-card cleared">
        <div class="rule-card-head"><span>${esc(f.label || f.kind)}</span><span class="chip missing">Struck out</span></div>
        <div class="rule-desc">${esc(f.reason || "")}</div>
      </div>`).join("");
    const regDays = h.register_snapshot_date ? daysBetween(h.register_snapshot_date) : null;
    const regStatus = {
      fresh: "up to date when checked", aging: "slightly aged when checked", old: "older snapshot (3–6 months)",
      stale: "too old: licence checks paused", missing: "no register loaded for this area",
    }[h.register_status] || "";
    const sv = h.sv_verification;
    const dates = [
      h.advert_last_seen ? ["Advert last seen on OpenRent", fmtDate(h.advert_last_seen)] : null,
      h.detected_at ? ["Flagged", fmtDate(h.detected_at)] : null,
      ["Council register copy", h.register_snapshot_date ? `${fmtDate(h.register_snapshot_date)} (${regDays}d old)${regStatus ? ` · ${regStatus}` : ""}` : "None loaded for this area"],
      sv && sv.verified_at ? ["Street View photo check", fmtDate(sv.verified_at)] : null,
    ].filter(Boolean);
    const safeHeldUrl = safeHttpUrl(h.url);
    const regLink = safeHttpUrl(h.council_register_url);
    panel.innerHTML = `
      <div class="dossier-header">
        <div>
          <h2>${esc(h.address)}</h2>
          <div class="dossier-subtitle">${esc(h.council || "")} · ${esc(h.postcode_outward || "")}${h.bedrooms ? ` · ${h.bedrooms} beds` : ""}${h.rent_pcm ? ` · £${Math.round(h.rent_pcm)}/mo` : ""} · Landlord <strong>${esc(h.agent_name || "")}</strong></div>
        </div>
      </div>

      <div class="verdict-callout held-back-callout">
        <div class="verdict-callout-top">
          <span>Flagged (not an alert): ${esc(reasonLabel)}</span>
          <span>${esc(flaggedStatusLabel(h))}</span>
        </div>
        <p>${esc(reasonText)}${duplicateLinkHtml(h) ? ` ${duplicateLinkHtml(h)}` : ""}</p>
      </div>

      ${addressSectionHtml(h)}

      <div class="section-block">
        <span class="section-label">How This Was Worked Out</span>
        ${ruleCardsHtml(h) || `<div class="card-sub">No finding still stands.</div>`}
        ${buildStreetCheckSvg(h)}
        ${struck ? `<div class="card-sub" style="margin:10px 0 4px;">Struck out by later checks:</div>${struck}` : ""}
      </div>

      ${buildStreetViewSectionHtml({ ...h, flag_kinds: h.findings || [] }, h.address)}

      <div class="section-block">
        <span class="section-label">Check It Yourself</span>
        <div class="verify-grid">
          ${safeHeldUrl ? `<a class="verify-link" href="${esc(safeHeldUrl)}" target="_blank" rel="noopener"><strong>OpenRent Advert ↗</strong><span>See original advert, photos &amp; rent</span></a>` : ""}
          ${regLink ? `<a class="verify-link" href="${esc(regLink)}" target="_blank" rel="noopener"><strong>${esc(h.council || "Council")} Register ↗</strong><span>Check for a licence</span></a>` : ""}
        </div>
      </div>

      <details class="expand-box">
        <summary><span>Full Check Notes</span><span></span></summary>
        <div class="expand-body">
          <span class="section-label">What Would Make This Legal</span>
          ${whatWouldMakeItLegalHtml(h)}
          <span class="section-label">When This Was Checked</span>
          <div class="freshness-box">
            <div class="freshness-grid">
              ${dates.map(([l, v]) => `<div><div class="freshness-label">${esc(l)}</div><div class="freshness-val">${esc(v)}</div></div>`).join("")}
            </div>
          </div>
          <div style="font-size:0.75rem;color:var(--text-2);">ID: <code>${esc(h.listing_id)}</code></div>
        </div>
      </details>
    `;
    panel.querySelectorAll(".duplicate-link").forEach((a) => a.addEventListener("click", (e) => {
      e.preventDefault();
      openListing(a.dataset.listing);
    }));
  }

  function renderPropertiesView({ preserveFocusId = null } = {}) {
    const savedWrap = document.querySelector(".saved-toggle-saved");
    if (savedWrap) savedWrap.classList.toggle("hidden", state.tier === "flagged");
    if (state.tier === "flagged") {
      renderSvToggleCounts();
      renderHeldBackView();
      return;
    }
    if (state.heldBackPanel) {
      // Back from the Flagged list: put the selected alert's dossier back.
      state.heldBackPanel = false;
      const sel = ((state.data && state.data.properties) || []).find((x) => x.listing_id === state.selectedId);
      if (sel) renderDossier(sel);
    }
    const list = getFilteredProperties();
    renderSvToggleCounts();
    document.getElementById("filtered-count").textContent = `${list.length} ${list.length === 1 ? "property" : "properties"}`;

    const listEl = document.getElementById("property-list");
    listEl.innerHTML = "";
    haloLayer.clearLayers();
    markerLayer.clearLayers();
    markerById = {};

    if (!list.length) {
      const statusHtml = state.search.trim()
        ? buildSearchStatusHtml(state.search)
        : `<div class="loading-state">No alerts match your current filters.<div style="margin-top:10px;"><button type="button" class="btn btn-sm" onclick="window.__resetAllFilters()">Reset filters</button></div></div>`;
      listEl.innerHTML = statusHtml;
      const panel = document.getElementById("dossier-panel");
      if (panel) panel.innerHTML = `<div class="loading-state">No alerts match your current filters.</div>`;
      updateMobileFilterBadge();
      syncSvRay();
      return;
    }
    updateMobileFilterBadge();

    const frag = document.createDocumentFragment();

    list.forEach((p) => {
      const tier = p.verdict_tier || "high_priority";
      const tierLabel = TIER_PLAIN_LABELS[tier] || p.verdict_label;
      const sv = p.sv_verification;
      const svOk = isSvConfirmed(p);
      const isSelected = state.selectedId === p.listing_id;
      const fillColor = svOk ? "#047857" : (TIER_COLORS[tier] || "#b45309");

      // Draw uncertainty halo on selected property
      if (isSelected && p.lat && p.lng) {
        const rad = Number(p.uncertainty_radius_m) || (svOk ? 9 : 24);
        L.circle([p.lat, p.lng], {
          radius: rad,
          color: fillColor,
          fillColor: fillColor,
          fillOpacity: 0.14,
          weight: 1.6,
          dashArray: "4 4",
        }).addTo(haloLayer);
      }

      let marker = null;
      if (p.lat != null && p.lng != null) {
        marker = L.circleMarker([p.lat, p.lng], {
          radius: isSelected ? 8.5 : (tier === "likely_illegal" ? 7 : 6),
          color: isSelected ? "#111827" : "#ffffff",
          weight: isSelected ? 2.4 : 1.5,
          fillColor: fillColor,
          fillOpacity: 0.92,
        }).addTo(markerLayer);
      }

      const dispAddr = p.determined_address || p.address;
      const ab = addressBasis(p);
      const svMatched = isSvMatched(p);
      const svCheckedNoMatch = svWasCompared(p) && !isSvConfirmed(p);
      if (marker) {
        const basisHint = svOk
          ? " · ✓ Street View matched"
          : (p.street_alternative_status === "stronger_match"
            ? " · Whole street checked"
            : (svCheckedNoMatch ? " · Street View checked" : ""));
        marker.bindPopup(
          `<div style="font-size:12px;line-height:1.4;">
            <strong>${esc(dispAddr)}</strong><br>
            <span>${esc(tierLabel)}${basisHint} · ${esc(p.council)}</span><br>
            <span>Estimated breach likelihood: ${pct(p.p_calibrated)}</span><br>
            <a href="#" onclick="event.preventDefault();window.__selectProp(${jsArg(p.listing_id)},false);">Open details →</a>
          </div>`
        );
        marker.on("click", () => selectProperty(p.listing_id, false, true));
        markerById[p.listing_id] = marker;
      }

      const card = document.createElement("div");
      card.className = `prop-card tier-${tier}${svOk ? " sv-confirmed" : ""}${isSelected ? " selected" : ""}`;
      card.dataset.id = p.listing_id;

      const topIssue = topFlag(p.calibrated_flags) || (p.calibrated_flags || [])[0] || null;
      const primaryIssueLabel = topIssue
        ? (topIssue.shadow_lead ? "Shadow HMO model lead" : topIssue.label)
        : "Housing compliance alert";
      const extraFlagCount = Math.max(0, (p.calibrated_flags || []).filter((f) => f.status !== "paused").length - 1);

      const primaryProofHtml = svMatched
        ? `<span class="chip sv-confirmed" title="${confirmBasis(p) === "number"
          ? `House number ${esc(String(p.sv_verification.door_number_read || ""))} read in the advert's photos and verified against Street View.`
          : "The advert's outside photo matches Google Street View of this house more closely than a neighbouring house."}">✓ ${confirmBasis(p) === "number" && p.sv_verification.door_number_read ? `Door #${esc(String(p.sv_verification.door_number_read))} confirmed` : "Street View matched"}</span>`
        : (p.street_alternative_status === "stronger_match"
          ? `<span class="chip fresh" title="${esc(ab.text || "")}">✓ Whole street checked</span>`
          : (svCheckedNoMatch
            ? `<span class="chip sv-checked" title="OpenRent exterior photo compared against Google Street View; no single house matched above threshold.">Street View checked</span>`
            : `<span class="chip ${ab.cls}" title="${esc(ab.text || "")}">${esc(ab.label)}</span>`));

      const isSavedCard = state.savedSet.has(p.listing_id);
      const bedRentBits = [
        p.bedrooms ? `${p.bedrooms} beds` : "Room let",
        p.rent_pcm ? `£${Math.round(p.rent_pcm)}/mo` : null,
      ].filter(Boolean).join(" · ");

      card.innerHTML = `
        <div class="card-top">
          <div>
            <div class="card-title">${esc(dispAddr)}</div>
            <div class="card-sub">${esc(p.council)} · ${esc(p.full_postcode || p.determined_postcode || p.postcode_outward || "")}</div>
          </div>
          <span class="verdict-badge verdict-${tier}" title="${esc(evidenceStrengthLabel(p))} — ${esc(formatLikelihoodSummary(p.p_calibrated, p.p_calibrated_ci95))}">${esc(tierLabel)}</span>
        </div>
        <div class="card-issue-line"><strong>${esc(primaryIssueLabel)}</strong>${extraFlagCount ? ` (+${extraFlagCount})` : ""}${bedRentBits ? ` · ${esc(bedRentBits)}` : ""}</div>
        <div class="card-proof-row">
          ${primaryProofHtml}
          ${isSavedCard ? `<span class="chip aging">★ Saved</span>` : ""}
        </div>
      `;

      card.tabIndex = 0;
      card.setAttribute("role", "button");
      card.setAttribute("aria-label", `Open dossier for ${dispAddr}`);
      card.addEventListener("click", () => selectProperty(p.listing_id, true, true));
      card.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          selectProperty(p.listing_id, true, true, true);
        }
      });
      frag.appendChild(card);
    });

    listEl.appendChild(frag);
    if (preserveFocusId) {
      const target = listEl.querySelector(`.prop-card[data-id="${CSS.escape(preserveFocusId)}"]`);
      if (target) target.focus({ preventScroll: true });
    }
    drawSelectedPortfolioArcs();
    syncSvRay();
  }

  function drawSelectedPortfolioArcs() {
    arcLayer.clearLayers();
    if (!state.selectedAgent || state.selectedAgent === "Unattributed Agent") return;
    const props = ((state.data && state.data.properties) || []).filter(
      (p) => p.agent_name === state.selectedAgent && p.lat && p.lng
    );
    if (props.length < 2) return;
    for (let i = 1; i < props.length; i++) {
      L.polyline([[props[0].lat, props[0].lng], [props[i].lat, props[i].lng]], {
        color: "#7e22ce",
        weight: 1.8,
        dashArray: "4 4",
        opacity: 0.75,
      }).addTo(arcLayer);
    }
  }

  function buildStreetViewSectionHtml(p, dispAddr) {
    const sv = p.sv_verification;
    if (!svWasCompared(p) && !(sv && (sv.door_run || sv.door_number_img_rel))) return "";

    const svDateStr = sv.verified_at ? `${fmtDate(sv.verified_at)} (${daysBetween(sv.verified_at)}d ago)` : null;
    const svAddr = sv.sv_reverse_address || "Target Street Frontage";
    const statusMap = {
      confirmed_match: ["✓ Door Confirmed", "sv-confirmed"],
      ambiguous_terrace: ["Similar Terrace Houses", "aging"],
      refuted_wrong_uprn: ["Candidate Door Ruled Out", "aging"],
      ray_confirmed_no_exterior_photo: ["Indoor Photos Only", "missing"],
      no_streetview_coverage: ["No Street View Coverage", "missing"],
    };
    const [badgeTxt, badgeCls] = statusMap[sv.status] || [titleCaseStreet(String(sv.status || "checked").replace(/_/g, " ")), "aging"];

    // Show the three photos whenever the comparison ran with all of them (confirmed,
    // ruled out, or look-alike terrace), so every Street View pill on the card has the
    // photos and numbers behind it here.
    const simPct = (v) => (v != null ? `${Math.round(v * 100)}%` : null);
    const showPhotos = Boolean(sv.openrent_img_rel && sv.sv_target_img_rel && sv.sv_contrast_img_rel);
    const isRuledOut = sv.status === "refuted_wrong_uprn";
    const isLookAlike = sv.status === "ambiguous_terrace";
    const neighbour = sv.contrast_address || "a neighbouring house";
    const targetCap = isSvConfirmed(p)
      ? (confirmBasis(p) === "number" ? `2. Matched by house number: Street View of ${svAddr}` : `2. Matched house: Street View of ${svAddr}`)
      : (isRuledOut ? `2. Ruled out: Street View of ${svAddr}` : `2. Suggested house: Street View of ${svAddr}`);
    const targetDetail = isSvConfirmed(p)
      ? "Google Street View of the house we matched the advert to."
      : (isRuledOut
        ? "Google Street View of the house first suggested for this advert. It doesn't match the advert photo, so it is not treated as this house."
        : "Google Street View of the house first suggested for this advert.");
    const imgs = showPhotos ? [
      {
        src: `./${sv.openrent_img_rel}`,
        cap: "1. Photo from the advert",
        detail: "Exterior photo taken from the OpenRent advert.",
        glow: sv.match_regions ? `./${sv.match_regions.advert}` : null,
      },
      {
        glow: sv.match_regions ? `./${sv.match_regions.target}` : null,
        src: `./${sv.sv_target_img_rel}`,
        cap: targetCap,
        detail: targetDetail,
      },
      {
        src: `./${sv.sv_contrast_img_rel}`,
        cap: `3. Neighbouring house: ${sv.contrast_address || "same street"}`,
        detail: "A neighbouring house on the same street, used for comparison.",
      },
    ] : [];

    const tSim = simPct(sv.target_similarity);
    const cSim = simPct(sv.contrast_similarity);
    const sweep = sv.sweep_summary && sv.sweep_summary.houses_checked > 1 ? sv.sweep_summary : null;
    let plainOutcome = "";
    let techContrastLine = "";
    if (showPhotos && isSvConfirmed(p) && confirmBasis(p) === "number") {
      plainOutcome = `The advert's photos show door number <strong>${esc(sv.door_number_read)}</strong>, matching ${esc(svAddr)} on Google Street View.`;
      const photoLeads = sv.contrast_margin != null && sv.contrast_margin > 0;
      techContrastLine = `This match rests on the house number, not the photo comparison: the advert's photos show the number <strong>${esc(sv.door_number_read)}</strong>, which fits ${esc(svAddr)} on the advertised street. `
        + (photoLeads
          ? `The photo comparison agrees: the advert photo is ${tSim} similar to Street View of ${esc(svAddr)}, against ${cSim} for the most similar neighbour, ${esc(neighbour)}.`
          : `On the photo alone this house can't be told from its neighbours: the advert photo is ${tSim} similar to Street View of ${esc(svAddr)} and ${cSim} similar to ${esc(neighbour)}, which is common on streets of look-alike houses. The photo doesn't contradict the number (we drop a number match if the photo is under 55% similar, or more than 15 points behind a neighbour), so the match stands.`);
    } else if (showPhotos && isSvConfirmed(p)) {
      plainOutcome = `The advert's exterior photo matches Google Street View of ${esc(svAddr)} more closely than neighbouring houses.`;
      techContrastLine = tSim && cSim
        ? `The advert photo is ${tSim} similar to Street View of ${esc(svAddr)}, versus ${cSim} for the most similar neighbouring house on the same street.`
        : "The advert photo matches Street View of this house more closely than a neighbouring house on the same street.";
    } else if (showPhotos && isRuledOut) {
      plainOutcome = `The advert's photo does not match ${esc(svAddr)}, so that suggested address was ruled out and the location stays at street level.`;
      const looksMoreLikeNeighbour = sv.contrast_margin != null && sv.contrast_margin < -0.02;
      techContrastLine = looksMoreLikeNeighbour
        ? `The advert photo is ${tSim} similar to Street View of ${esc(svAddr)}, the house first suggested for this advert, and ${cSim} similar to ${esc(neighbour)}. It looks more like the neighbour than the suggested house, so ${esc(svAddr)} is ruled out.`
        : `The advert photo is only ${tSim} similar to Street View of ${esc(svAddr)}, the house first suggested for this advert (${cSim} for ${esc(neighbour)}). A photo has to be at least 55% similar before we even consider it a possible match, and at least 82% with a lead of at least 20 points over the most similar other house to confirm it, so ${esc(svAddr)} is ruled out.`;
      if (sweep) {
        const bSim = simPct(sweep.best_similarity) || cSim;
        const sSim = simPct(sweep.second_similarity);
        techContrastLine += ` We also compared the advert photo against ${sweep.houses_checked} candidate houses along the street${sweep.expanded_street ? " (expanding beyond the map pin)" : ""} and none matched clearly enough to confirm${bSim ? ` (closest was ${bSim}${sSim ? ` vs ${sSim} for the next closest` : ""})` : ""}, so we don't name another house and the location stays at street level.`;
      } else {
        techContrastLine += " We don't name another house instead, so the location stays at street level.";
      }
    } else if (showPhotos && isLookAlike) {
      plainOutcome = "Houses along this terrace look too similar in Street View to confirm one exact door, so the location stays at street level.";
      techContrastLine = sweep
        ? `We compared the advert photo against ${sweep.houses_checked} candidate houses along the street${sweep.expanded_street ? " (expanding beyond the map pin)" : ""} (${tSim} for ${esc(svAddr)} vs ${cSim} for ${esc(neighbour)}). To confirm a house we need at least 82% similarity and a lead of at least 20 points over the next closest house, so this isn't enough to say which house it is. The location stays at street level.`
        : `The advert photo is ${tSim} similar to Street View of ${esc(svAddr)} and ${cSim} similar to ${esc(neighbour)}. To confirm a house we need at least 82% similarity and a lead of at least 20 points over the neighbour, so this isn't enough to say which house it is. The location stays at street level.`;
    }
    const glowToggle = sv.match_regions
      ? `<label class="sv-glow-toggle"><input type="checkbox"${isRuledOut ? "" : " checked"} onchange="this.closest('.expand-body').classList.toggle('sv-glow-off', !this.checked)"> Show matching regions</label>`
      : "";
    const glowExplainHtml = sv.match_regions
      ? `<p class="method-reconcile">The glow marks the regions of the advert photo and of Street View that the image model (DINOv2) finds alike, and each number marks the same feature in both photos (enlarge a photo to read the numbers). Sky and clouds are detected and left out, and only matches that fit one consistent change of viewpoint between the two photos are shown. This explains the image model's part of the similarity score; the score also weighs colour, window layout and other measures.${isRuledOut ? " Here the house was ruled out, so the glow shows only features that look alike, such as windows, not that it is the same house; it starts switched off." : ""}</p>`
      : "";
    const comparePayload = imgs.length ? esc(JSON.stringify(imgs.map((im) => ({ src: im.src, cap: im.cap, detail: im.detail, glow: im.glow || null })))) : "";
    const compareBtn = imgs.length >= 2
      ? `<button type="button" class="btn btn-xs" onclick="window.__openCompareLightbox(this.dataset.imgs, ${jsArg(svAddr)})" data-imgs="${comparePayload}">Compare side-by-side ⤢</button>`
      : "";
    const galleryHtml = imgs.length
      ? `<p class="sv-compare-explainer">${plainOutcome} Click a photo or use Compare side-by-side to inspect full size.</p>
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;margin-bottom:6px;">${glowToggle}${compareBtn}</div>
        <div class="sv-compare-grid${imgs.length >= 3 ? " sv-compare-has-neighbour" : ""}">${imgs.map((im) => `
          <div class="sv-img-card" tabindex="0" role="button" aria-label="${esc(im.cap)}" data-imgs="${comparePayload}" onclick="window.__openCompareLightbox(this.dataset.imgs, ${jsArg(svAddr)})" onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();this.click();}">
            <div class="sv-img-frame">
              <img src="${esc(im.src)}" alt="${esc(im.cap)}" loading="lazy">
              ${im.glow ? `<img class="sv-glow" src="${esc(im.glow)}" alt="" aria-hidden="true" loading="lazy">` : ""}
            </div>
            <div class="sv-img-cap"><span>${esc(im.cap)}</span><span>⤢</span></div>
          </div>
        `).join("")}</div>`
      : "";

    const imgCard = (im) => `
          <div class="sv-img-card" tabindex="0" role="button" aria-label="${esc(im.cap)}" onclick="window.__openLightbox(${jsArg(im.src)},${jsArg(im.cap + " — " + im.detail)})" onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();this.click();}">
            <img src="${esc(im.src)}" alt="${esc(im.cap)}" loading="lazy">
            <div class="sv-img-cap"><span>${esc(im.cap)}</span><span>⤢</span></div>
          </div>`;

    // The house number read in the advert's own photo.
    const numberHtml = sv.door_number_img_rel ? `
      <div class="sv-evidence-block">
        <p class="sv-compare-explainer"><strong>House number in the advert:</strong> the number <strong>${esc(sv.door_number_read || "")}</strong> was read in this advert photo, and a house with that number on the advertised street is ${sv.match_source === "door_number" || sv.match_source === "pin_target"
          ? `<strong>${esc(svAddr)}</strong>, on the advertised street. ${sv.contrast_margin != null && sv.contrast_margin > 0
            ? "The Street View photo comparison also favours this house over its neighbours."
            : "The Street View photo comparison can't tell it from its neighbours, but doesn't contradict it (see below)."}`
          : "on the advertised street."}</p>
        <div class="sv-compare-grid">${imgCard({
          src: `./${sv.door_number_img_rel}`,
          cap: `Advert photo showing ${sv.door_number_read || "the number"}`,
          detail: "Photo from the OpenRent advert. The house number was read from it automatically.",
        })}</div>
      </div>` : "";

    // Street View narrowed the advert photo to a short run of next-door houses.
    const run = sv.door_run;
    const runHouses = run ? (run.houses || []).filter((h) => h.img_rel) : [];
    const runHtml = run && runHouses.length ? `
      <div class="sv-evidence-block">
        <p class="sv-compare-explainer"><strong>Houses Street View narrowed it to:</strong> ${esc(run.note || "")} Below are the advert photo and Street View of each of these houses.</p>
        <div class="sv-compare-grid">${[
          sv.openrent_img_rel ? imgCard({ src: `./${sv.openrent_img_rel}`, cap: "Photo from the advert", detail: "Exterior photo taken from the OpenRent advert." }) : "",
          ...runHouses.map((h) => imgCard({
            src: `./${h.img_rel}`,
            cap: `${h.address || "Door " + h.door}${h.posterior != null ? ` (${Math.round(h.posterior * 100)}% of photo match)` : ""}`,
            detail: `Google Street View of ${h.address || "door " + h.door}, one of the houses the advert photo most resembles.`,
          })),
        ].join("")}</div>
      </div>` : "";

    // The houses the advert photo could show around a confirmed match, and their shares.
    const frame = sv.view_set && (sv.view_set.houses || []).length > 1 ? sv.view_set.houses : null;
    const roleTxt = { match: "Matched house", lower: "Next door", higher: "Next door", next: "Next door" };
    const houseName = (h) => h.address
      ? `${esc(h.address)}${h.door_inferred ? ' <span class="sv-frame-role">(number worked out from the map: no EPC record)</span>' : ""}`
      : "Unnumbered house (on the map, no address record)";
    const licTxt = (h) => h.licensed === true ? "Licensed" : h.licensed === false ? "None found" : "Can't check";
    const frameHtml = frame ? `
      <div class="sv-evidence-block">
        <p class="sv-compare-explainer"><strong>Houses the photo could show:</strong> An outside photo often includes the house next door, so we check every neighbouring door visible in the frame.</p>
        <table class="sv-frame-table">
          <thead><tr><th>House</th><th>Chance photo shows this house</th><th>Council licence</th><th>EPC band</th></tr></thead>
          <tbody>${frame.map((h) => `
            <tr${h.role === "match" ? ' class="sv-frame-match"' : ""}>
              <td>${houseName(h)}<br><span class="sv-frame-role">${roleTxt[h.role] || ""}</span></td>
              <td>${Math.round((h.share || 0) * 100)}%</td>
              <td>${licTxt(h)}</td>
              <td>${esc(h.epc_band || "No EPC")}</td>
            </tr>`).join("")}
          </tbody>
        </table>
      </div>` : "";

    const marginStr = sv.contrast_margin != null
      ? `${sv.contrast_margin >= 0 ? "+" : ""}${(sv.contrast_margin * 100).toFixed(1)}%`
      : "N/A";
    const idDelta = sv.p_identity_before != null && sv.p_identity_after != null
      ? `${pct(sv.p_identity_before)} → ${pct(sv.p_identity_after)}`
      : "N/A";

    const metricsHtml = `
      <div class="sv-metrics-row">
        <div class="sv-metric-pill"><span>Target Frontage</span><strong>${esc(svAddr)}</strong></div>
        <div class="sv-metric-pill"><span>Camera Ray Offset</span><strong>${sv.ray_lateral_offset_m != null ? sv.ray_lateral_offset_m + " m" : "Street ray"}</strong></div>
        <div class="sv-metric-pill"><span>Frontage Match</span><strong>${sv.target_similarity != null ? (sv.target_similarity * 100).toFixed(1) + "%" : (sv.has_exterior_photo ? "N/A" : "Interior only")}</strong></div>
        <div class="sv-metric-pill"><span>Margin vs Neighbour</span><strong>${marginStr}</strong></div>
        ${sweep ? `<div class="sv-metric-pill"><span>Houses Checked</span><strong>${sweep.houses_checked}</strong></div>` : ""}
        <div class="sv-metric-pill"><span>House Confidence</span><strong>${idDelta}</strong></div>
      </div>
    `;

    const runShown = Boolean(sv.door_run && (sv.door_run.houses || []).some((h) => h.img_rel));
    const summaryNote = sv.status === "refuted_wrong_uprn" && runShown
      ? `<div class="sv-summary-box"><strong>No single house matched:</strong> the photo didn't match the first house suggested for this advert, but Street View narrowed it to the next-door houses shown above. We don't name one of them, so the location stays at street level (<strong>${esc(dispAddr)}</strong>).</div>`
      : sv.status === "refuted_wrong_uprn"
      ? `<div class="sv-summary-box"><strong>Candidate door ruled out:</strong> Street View ruled out the first candidate door${sv.has_exterior_photo ? " by photo" : " from the advert's own Street View view"}${sweep ? ` and compared ${sweep.houses_checked} candidate houses along the street without a clear match` : ""}, so the location stays at street level (<strong>${esc(dispAddr)}</strong>). ${(p.flag_kinds || []).some((k) => k.startsWith("no_licence_"))
          ? (p.street_alternative_status === "stronger_match"
              ? "The licence alert still stands because no building on this street holds a matching HMO licence."
              : "The street-level licence alert still stands at reduced confidence because some homes on this street hold a licence.")
          : "The remaining alert is about the advert itself, so it doesn't depend on which house it is."}</div>`
      : "";
    const techDetailsBody = [
      svWasCompared(p) ? metricsHtml : "",
      techContrastLine ? `<p class="method-reconcile">${techContrastLine}</p>` : "",
      glowExplainHtml,
      sv.evidence_summary ? `<div class="sv-tech-log"><div>${sv.evidence_summary.split(" | ").map((x) => esc(x)).join("<br>")}</div></div>` : "",
    ].filter(Boolean).join("");
    const svTechDrawer = techDetailsBody
      ? `<details class="method-breakdown"><summary>Image matching scores &amp; technical details</summary><div class="method-breakdown-body">${techDetailsBody}</div></details>`
      : "";

    return `
      <details class="expand-box sv-section-card ${sv.status === "confirmed_match" ? "sv-confirmed" : ""}"${isSvConfirmed(p) ? " open" : ""}>
        <summary>
          <span>Street View &amp; Computer Vision Frontage Verification${svDateStr ? " · " + fmtDate(sv.verified_at) : ""}</span>
          <span class="chip ${badgeCls}">${esc(badgeTxt)}</span>
        </summary>
        <div class="expand-body${sv.match_regions && isRuledOut ? " sv-glow-off" : ""}">
          ${numberHtml}
          ${galleryHtml}
          ${frameHtml}
          ${runHtml}
          ${summaryNote}
          ${svTechDrawer}
          ${safeHttpUrl(p.streetview_url) ? `<div><a class="btn btn-sm" href="${esc(safeHttpUrl(p.streetview_url))}" target="_blank" rel="noopener">Open Google Street View ↗</a></div>` : ""}
        </div>
      </details>
    `;
  }

  // Every lawful route out of each finding, with the statute that provides it. A finding
  // is wrong for this property if any route applies.
  function whatWouldMakeItLegalHtml(p) {
    const catalog = (state.data && state.data.rule_catalog) || {};
    const council = esc(p.council || "the council");
    const snap = p.register_snapshot_date ? fmtDateLong(p.register_snapshot_date) : "our register copy";
    const regRef = p.register_extract ? "; see <em>Our copy of the register</em> above" : "";
    const licensed = (scheme) => `<strong>A recent licence:</strong> ${/^[aeiou]/i.test(scheme) ? "An" : "A"} ${scheme} licence for this address from ${council}. None is in our copy of the register (dated ${snap}${regRef}), so it would have to be one granted since, or one filed under an address we couldn't match.`;
    const dulyMade = `<strong>Pending application:</strong> A licence application "duly made" to ${council} before the advert ran. That is a defence while it is decided (Housing Act 2004 ss.72(4)(b), 95(3)(b)).`;
    const ten = `<strong>Temporary exemption:</strong> A Temporary Exemption Notice from ${council} while the landlord takes steps to stop it needing a licence: up to 3 months, renewable once (ss.62, 86).`;
    const routes = {
      no_licence_mandatory: [
        licensed("mandatory HMO"),
        dulyMade,
        "<strong>Fewer than 5 occupiers:</strong> The mandatory scheme covers 5 or more people forming 2 or more households (Licensing of HMOs (Prescribed Description) (England) Order 2018). The advert's bedroom count suggests 5+, but bedrooms are not people.",
        "<strong>Single household:</strong> A family (couples, parents, children, grandparents, siblings, including step- and foster relations) or a resident landlord with up to 2 lodgers is not an HMO (s.258; Sch. 14 para 6).",
        "<strong>Exempt building:</strong> Managed by a university or college under an approved code, owned by a council or housing association, or one of the other Schedule 14 exemptions.",
        ten,
      ],
      no_licence_additional: [
        licensed("additional HMO"),
        dulyMade,
        "<strong>Fewer than 3 occupiers or one household:</strong> Additional licensing covers smaller HMOs, usually 3–4 people from 2+ households (s.254, s.258).",
        `<strong>Outside the designated zone:</strong> We place the property by postcode district, which can be wider than ${council}'s designated wards: check the scheme map.`,
        "<strong>Exempt building:</strong> Under Schedule 14, as for mandatory licensing.",
        ten,
      ],
      no_licence_selective: [
        licensed("selective"),
        "<strong>HMO licence instead:</strong> A house licensed as an HMO doesn't also need a selective licence (s.85).",
        dulyMade,
        `<strong>Outside the zone or exempt tenancy:</strong> Outside ${council}'s designation area, or an exempt tenancy (for example a social landlord's or a business tenancy).`,
        ten,
      ],
      lapsed_licence: [
        `<strong>Renewed licence or pending renewal:</strong> A renewed licence from ${council} or a renewal application made before the old licence expired (s.72(4)(b)).`,
        "<strong>No longer an HMO:</strong> No longer let as a shared house since the licence lapsed.",
      ],
      over_occupancy: [
        "<strong>Within occupancy cap:</strong> Fewer occupiers than the licence's cap, or a licence varied to allow more (s.69). The advert's numbers may count rooms, not people.",
      ],
      mees_breach: [
        "<strong>Newer EPC:</strong> A newer certificate at Band E or better; the certificate we matched may be out of date.",
        "<strong>Registered exemption:</strong> A valid exemption on the PRS Exemptions Register (e.g. all improvements made or £3,500 cap reached, wall insulation harm, third-party consent refused, devaluation over 5%, or a 6-month new-landlord exemption; 2015 Regs, Part 3).",
        "<strong>Uncovered tenancy:</strong> Not an assured, regulated or agricultural tenancy, or a home not legally required to have an EPC.",
      ],
      room_count_inflation: [
        "<strong>Rooms meet size minimums:</strong> At least 6.51 m² for one adult, 10.22 m² for two, and 4.64 m² for a child under 10 (Licensing of HMOs Regs 2018).",
        "<strong>Approved extension or conversion:</strong> Work since the EPC that added rooms with building-control sign-off, making the EPC room count out of date.",
        "<strong>Non-bedroom rooms:</strong> Rooms advertised that aren't let as bedrooms.",
      ],
      undersized_room_indicator: [
        "<strong>Rooms meet minimum size:</strong> Rooms at least 6.51 m² for one adult despite the low rent (a cheap room is a warning sign, not a measurement).",
      ],
      discriminatory_terms: [
        "<strong>Individual affordability check (pre-1 May 2026):</strong> Seen before 1 May 2026, with affordability checked case by case rather than a blanket refusal (Equality Act 2010, s.19).",
        "<strong>Statutory insurance/mortgage exception (from 1 May 2026):</strong> Insurance or mortgage terms barring children or benefit claimants where Renters' Rights Act exceptions apply (ss.33–35).",
      ],
      rental_bidding: [
        "<strong>Fixed rent accepted:</strong> The words don't invite more than the stated rent (for example \"offers\" about the move-in date). Accepting the advertised rent is lawful.",
      ],
      rent_in_advance: [
        "<strong>Permitted initial rent only:</strong> The rent is asked for after the tenancy starts, or it is only the first rent payment allowed before the tenancy (Housing Act 1988 s.4B(2)).",
      ],
    };
    const kinds = Array.from(new Set((p.calibrated_flags || [])
      .filter((f) => f.status !== "paused" && !f.shadow_lead && f.kind !== "shadow_hmo_indicator")
      .map((f) => f.kind)));
    const groups = kinds.filter((k) => routes[k]).map((k) => `
      <div class="legal-route">
        <strong>${esc((catalog[k] && catalog[k].label) || k)}: legal if any of these hold</strong>
        <ul>${routes[k].map((r) => `<li>${r}</li>`).join("")}</ul>
      </div>`).join("");
    const shadow = (p.calibrated_flags || []).some((f) => f.status !== "paused" && (f.shadow_lead || f.kind === "shadow_hmo_indicator"))
      ? `<div class="legal-route"><strong>Shadow HMO signal: legal if any of these hold</strong><ul><li><strong>Single household or under 3 occupiers:</strong> Let to one household (s.258) or fewer than 3 people; the signal reads only the advert.</li><li><strong>Licensed address:</strong> An HMO licence for the address, which this advert-only signal doesn't check.</li><li><strong>Exempt building:</strong> Under Schedule 14 (for example university-managed student halls).</li></ul></div>`
      : "";
    return `<div class="legal-defences-box">${groups || shadow
      ? groups + shadow
      : "<div>A written exemption or an updated official record issued after the dates below.</div>"}</div>`;
  }

  // Shared by the alert dossier and the held-back summary.
  function ruleCardsHtml(p) {
    const catalog = (state.data && state.data.rule_catalog) || {};
    const dispAddr = p.determined_address || p.address || "this property";
    const council = p.council || "the council";
    const scoredFlags = (p.calibrated_flags || []).filter((f) => f.status !== "paused" && !f.advisory_only && f.category !== "advisory");
    const singleScored = scoredFlags.length === 1;

    return (p.calibrated_flags || []).map((f) => {
      const meta = catalog[f.kind] || {};
      const isUnvalidatedHouse = f.p_identity === 0 && /cap this house-match estimate at 0%/i.test(f.identity_note || "");
      const isPaused = f.status === "paused" || isUnvalidatedHouse;
      const isAdvisory = Boolean(f.advisory_only || f.category === "advisory");
      const cls = isPaused ? "cleared" : ((isAdvisory || f.category === "indicative") ? "indicative" : "");
      const chipCls = (isPaused || isAdvisory) ? "missing" : (f.category === "statutory" ? "statutory" : "indicative");
      const badgeTxt = isUnvalidatedHouse
        ? "Not scored (validation pending)"
        : (isPaused
          ? "Paused (old/missing register)"
          : (isAdvisory
            ? "Note · does not affect score"
            : (f.shadow_lead
              ? `Model Lead · ${pct(f.p_joint)}`
              : (singleScored
                ? (f.category === "statutory" ? "Statutory rule" : "Supporting indicator")
                : `${f.category === "statutory" ? "Est. breach likelihood" : "Warning sign"} · ${pct(f.p_joint)}`))))
      const ruleDesc = isUnvalidatedHouse
        ? "Single-house record matching has not yet been validated against ground-truth outcomes."
        : (isPaused && f.refuted_reason
          ? f.refuted_reason
          : (f.shadow_lead
            ? "Standard checks could not settle this listing, so our trained model scored its wording and price. It highlights this advert as a possible unlicensed shared house."
            : ruleExplanationOnly(f, meta)));

      if (isPaused || isAdvisory || f.shadow_lead || f.p_breach == null) {
        return `
          <div class="rule-card ${cls}">
            <div class="rule-card-head">
              <span>${esc(f.label)}</span>
              <span class="chip ${chipCls}">${esc(badgeTxt)}</span>
            </div>
            <div class="rule-desc">${esc(ruleDesc)}</div>
            ${f.statute && f.kind !== "shadow_hmo_indicator" ? `<div class="rule-statute">Legal rule: ${esc(f.statute)}</div>` : ""}
          </div>
        `;
      }

      const regSnap = p.register_snapshot_date ? fmtDateLong(p.register_snapshot_date) : null;
      const regEff = p.register_effective_date ? fmtDateLong(p.register_effective_date) : null;
      const ci = Array.isArray(f.p_joint_ci95) && (f.p_joint_ci95[1] - f.p_joint_ci95[0]) > 0.005 ? f.p_joint_ci95 : null;
      const startLong = p.advert_start_date ? fmtDateLong(p.advert_start_date) : null;
      const seenLong = p.advert_last_seen ? fmtDateLong(p.advert_last_seen) : (p.detected_at ? fmtDateLong(p.detected_at) : null);

      // Key evidence (only facts not already stated in the dossier header/address box)
      const bullets = [];
      if (f.scope === "licence" || f.kind === "lapsed_licence" || f.kind === "over_occupancy") {
        const regText = regSnap
          ? `Checked ${council}'s register copy dated ${regSnap}${regEff && regEff !== regSnap ? ` (covering licences issued up to ${regEff})` : ""}.`
          : `Checked available ${council} licensing records.`;
        bullets.push(["Register copy", regText]);
      }
      if (f.scope === "licence" && p.absent_months > 0 && regEff) {
        const todayIso = (state.data && state.data.generated_at && String(state.data.generated_at).slice(0, 10)) || new Date().toISOString().slice(0, 10);
        const startInPast = p.advert_start_date && String(p.advert_start_date).slice(0, 10) <= todayIso;
        const refDateText = p.advert_starts_later && startLong
          ? `The tenancy ${startInPast ? "was due to start" : "starts"} on ${startLong}, ${Number(p.absent_months).toFixed(1)} months after the register copy covers.`
          : `We recorded this advert ${Number(p.absent_months).toFixed(1)} months after the register copy covers.`;
        bullets.push(["Register timing", `${refDateText} A licence granted or applied for since would not appear here.`]);
      }
      if (f.kind === "mees_breach" && p.epc_current_band) {
        bullets.push(["Energy certificate", `Official record rated Band ${p.epc_current_band}${p.epc_lmk_key ? ` (${p.epc_lmk_key})` : ""}.`]);
      }
      if (f.kind === "over_occupancy" && p.bedrooms) {
        bullets.push(["Advertised capacity", `Listed with ${p.bedrooms} bedrooms, above the permitted licence cap.`]);
      }
      if (!bullets.length) {
        const adFacts = [];
        if (p.bedrooms) adFacts.push(`${p.bedrooms} bedrooms`);
        if (p.rent_pcm) adFacts.push(`£${Math.round(p.rent_pcm)} per month`);
        bullets.push([
          "Advertised details",
          `OpenRent listing at ${dispAddr}${adFacts.length ? ` (${adFacts.join(", ")})` : ""}${seenLong ? `, recorded on ${seenLong}` : ""}.`,
        ]);
      }

      // Limitations (single concise caveat; avoid repeating top banner likelihood on single-flag cards)
      const limitClause = f.scope === "licence"
        ? `Cannot detect licences granted or applications submitted after ${regEff || regSnap || "our register copy"}; verify against the live register below.`
        : "Only live official records or an inspection can prove a breach.";
      const confPara = singleScored
        ? limitClause
        : `${formatLikelihoodSummary(f.p_joint, ci)}. ${limitClause}`;

      // Meaningful labels for technical breakdown table
      const idLabel = f.scope === "advert"
        ? null
        : isSvConfirmed(p)
          ? "Likelihood of identifying the correct property"
          : (p.street_alternative_status === "stronger_match"
            ? "Estimated likelihood the advert names the right street"
            : "Estimated likelihood this advert is an unlicensed property on the street");
      const breachLabel = f.scope === "licence"
        ? "Estimated likelihood that a licence is required"
        : (f.kind === "mees_breach"
          ? "Estimated likelihood the energy rating breaches legal rules"
          : "Estimated likelihood that this rule applies");
      const showFreshRow = f.scope === "licence" || f.kind === "lapsed_licence" || f.kind === "over_occupancy" || f.freshness_factor < 0.999;
      const freshLabel = f.scope === "licence"
        ? "Estimated likelihood the property remains unlicensed since the register snapshot"
        : "Estimated likelihood the record remains current";
      const isLowerBound = Boolean(ci && Math.round((Number(f.p_joint) || 0) * 100) <= Math.round(ci[0] * 100));
      const combinedRowLabel = isLowerBound
        ? "Combined estimate (cautious lower bound)"
        : "Combined overall estimate";

      const tableRows = [
        idLabel ? `<tr><td>${esc(idLabel)}</td><td>${pct(f.p_identity)}</td></tr>` : "",
        `<tr><td>${esc(breachLabel)}</td><td>${pct(f.p_breach)}</td></tr>`,
        showFreshRow ? `<tr><td>${esc(freshLabel)}</td><td>${pct(f.freshness_factor)}</td></tr>` : "",
        `<tr><td><strong>${esc(combinedRowLabel)}</strong></td><td><strong>${pct(f.p_joint)}</strong></td></tr>`,
        ci ? `<tr><td>Plausible range (95% interval)</td><td>${pct(ci[0])}–${pct(ci[1])}</td></tr>` : "",
      ].filter(Boolean).join("");

      const reconcileNote = ci
        ? "The combined estimate multiplies the factors above, using the cautious lower end of our property-matching estimate. The plausible range reflects uncertainty in property matching up to its upper 95% bound."
        : "The combined estimate multiplies the factors above together rather than averaging them.";
      const idNoteClean = cleanIdentityNote(f.identity_note);
      const staleNoteClean = cleanStalenessNote(f.staleness_note);

      return `
        <div class="rule-card ${cls}">
          <div class="rule-card-head">
            <span>${esc(f.label)}</span>
            <span class="chip ${chipCls}">${esc(badgeTxt)}</span>
          </div>
          ${ruleDesc ? `<div class="report-subhead">The rule</div><p class="report-lead">${esc(ruleDesc)}</p>` : ""}
          <div class="report-subhead">Key evidence</div>
          <ul class="report-bullets">
            ${bullets.map(([lead, det]) => `<li><strong>${esc(lead)}:</strong> ${esc(det)}</li>`).join("")}
          </ul>
          <div class="report-subhead">Limitations</div>
          <p class="report-limitations">${esc(confPara)}</p>
          <details class="method-breakdown">
            <summary>How the score was calculated (technical breakdown)</summary>
            <div class="method-breakdown-body">
              <table class="method-table">
                <thead><tr><th>Factor measured</th><th>Estimate</th></tr></thead>
                <tbody>${tableRows}</tbody>
              </table>
              <p class="method-reconcile">${esc(reconcileNote)}</p>
              ${idNoteClean ? `<div>${esc(idNoteClean)}</div>` : ""}
              ${staleNoteClean ? `<div>${esc(staleNoteClean)}</div>` : ""}
              ${f.statute && f.kind !== "shadow_hmo_indicator" ? `<div class="rule-statute">Statutory basis: ${esc(f.statute)}</div>` : ""}
            </div>
          </details>
        </div>
      `;
    }).join("");
  }

  function addressSectionHtml(p) {
    const addr = addressBasis(p);
    const links = (addr.links || []).filter(([, u]) => safeHttpUrl(u));
    return `
      <div class="section-block">
        <span class="section-label">How We Know the Address</span>
        <div class="address-basis address-basis-${addr.key}">
          <div class="address-basis-head"><span class="chip ${addr.cls}">${esc(addr.label)}</span>${svWasCompared(p) && !isSvConfirmed(p) ? `<span class="chip sv-checked" title="OpenRent exterior photo compared against Google Street View; no single house matched above threshold.">Street View checked</span>` : ""}</div>
          <div class="report-headline">${esc(addr.headline || addr.label)}</div>
          ${addr.summary ? `<p class="report-lead">${esc(addr.summary)}</p>` : ""}
          ${addr.bullets && addr.bullets.length ? `
            <ul class="report-bullets">${addr.bullets.map(([lead, det]) => `<li><strong>${esc(lead)}:</strong> ${esc(det)}</li>`).join("")}</ul>
          ` : ""}
          ${addr.limitations ? `<p class="report-limitations">${esc(addr.limitations)}</p>` : ""}
          ${addr.technical ? `
            <details class="method-breakdown">
              <summary>Technical details for street-level matching</summary>
              <div class="method-breakdown-body"><p class="method-reconcile">${esc(addr.technical)}</p></div>
            </details>
          ` : ""}
          ${svNoMatchNote(p) ? `<p class="sv-no-match-note">${esc(svNoMatchNote(p))}</p>` : ""}
          ${p.sv_check_pending ? `<p class="sv-pending-note"><span class="chip sv-pending">Street View check pending</span> Comparing the advert's photos with Street View could confirm which house this is, once that check runs.</p>` : ""}
          ${links.length ? `<div class="address-basis-links">${links.map(([t, u]) => `<a class="btn btn-sm" href="${esc(safeHttpUrl(u))}" target="_blank" rel="noopener">${esc(t)} ↗</a>`).join("")}</div>` : ""}
        </div>
      </div>
    `;
  }

  function registerSourceLabel(url) {
    const u = String(url || "");
    if (/whatdotheyknow\.com/i.test(u)) return "WhatDoTheyKnow FOI response";
    if (/metastreet|tascomi/i.test(u)) return "Council's online register";
    return "Council's published register";
  }

  // Our copy of the council's register for this street: what the check was made against.
  function registerCopyHtml(p, regLookup) {
    const ex = p.register_extract;
    const reg = ((state.data && state.data.registers) || []).find((r) => r.council === p.council);
    if (!ex || !reg) return "";
    const street = titleCaseStreet(ex.street_key || "");
    const shown = ex.licences || [];
    const holderCol = shown.some((l) => l.holder);
    const refCol = shown.some((l) => l.licence_ref);
    const rows = shown.map((l) => `
      <tr>
        <td>${esc(l.address || "")}</td>
        <td>${esc(l.scheme || "")}${l.max_persons ? `<div class="card-sub">max ${l.max_persons} people${l.max_households ? `, ${l.max_households} households` : ""}</div>` : ""}</td>
        <td>${l.expires ? `to ${esc(fmtDate(l.expires))}` : (l.issued ? `from ${esc(fmtDate(l.issued))}` : "")}${l.status ? `<div class="card-sub">${esc(l.status)}</div>` : ""}</td>
        ${refCol ? `<td>${esc(l.licence_ref || "–")}</td>` : ""}
        ${holderCol ? `<td>${esc(l.holder || "–")}</td>` : ""}
      </tr>`).join("");
    const safeSrcUrl = safeHttpUrl(reg.source_url);
    const safeLiveUrl = safeHttpUrl(regLookup && regLookup.url);
    const sources = [
      safeSrcUrl ? `<a href="${esc(safeSrcUrl)}" target="_blank" rel="noopener">Source: ${esc(registerSourceLabel(safeSrcUrl))} ↗</a>` : "",
      safeLiveUrl ? `<a href="${esc(safeLiveUrl)}" target="_blank" rel="noopener">Live register ↗</a>` : "",
    ].filter(Boolean).join(" · ");
    return `
      <details class="expand-box register-copy">
        <summary>
          <span>Our copy of the ${esc(p.council)} register: ${street ? esc(street) : "this street"}</span>
          <span class="chip">${ex.n_licences} licence${ex.n_licences === 1 ? "" : "s"}</span>
        </summary>
        <div class="expand-body">
          <div class="card-sub">Copy dated ${esc(fmtDate(reg.snapshot_date))}. ${ex.n_licences
            ? `Every licence on ${street ? esc(street) : "the street"} in it${ex.n_licences > shown.length ? ` (first ${shown.length} shown)` : ""}. Licence holders are shown under pseudonyms.`
            : `It has no licence on ${street ? esc(street) : "this street"}.`} A licence granted since the copy was taken won't be here: check the live register.</div>
          ${rows ? `<div class="register-copy-scroll"><table class="prob-table">
            <thead><tr><th>Address</th><th>Scheme</th><th>Licence</th>${refCol ? "<th>Ref</th>" : ""}${holderCol ? "<th>Holder</th>" : ""}</tr></thead>
            <tbody>${rows}</tbody></table></div>` : ""}
          <div class="card-sub" style="margin-top:6px;">${reg.table_path ? `<button type="button" class="btn btn-xs" onclick="window.__openRegister(${jsArg(p.council)}, ${jsArg(street)}, ${jsArg(p.postcode_outward || "")})">View our copy of the register</button> ` : ""}${sources}</div>
        </div>
      </details>`;
  }

  function titleCaseStreet(s) {
    return String(s).replace(/\b([a-z])/g, (m) => m.toUpperCase());
  }

  function renderDossier(p) {
    const panel = document.getElementById("dossier-panel");
    state.selectedHeldBack = null;  // a held-back panel still loading mustn't replace this
    const tier = p.verdict_tier || "high_priority";
    const tierLabel = TIER_PLAIN_LABELS[tier] || p.verdict_label;
    const dispAddr = p.determined_address || p.address;
    const isSaved = state.savedSet.has(p.listing_id);
    const numId = String(p.listing_id || "").replace(/^openrent-/, "");
    const openrentLink = openrentUrl(p);
    const catalog = (state.data && state.data.rule_catalog) || {};

    const detectedDays = daysBetween(p.detected_at);
    const regDaysToday = daysBetween(p.register_snapshot_date);
    const sv = p.sv_verification;
    const svDateStr = svWasCompared(p) && sv.verified_at ? `${fmtDate(sv.verified_at)} (${daysBetween(sv.verified_at)}d ago)` : null;

    // 1. How This Was Worked Out (plain-English active issue cards + street-check SVG + landlord prior + ML discovery)
    const activeRulesHtml = ruleCardsHtml(p);

    const streetSvgHtml = buildStreetCheckSvg(p);

    // A landlord's other homes can only lower a finding (calibration clamps the factor
    // to 0.85-1), so there's no "other flagged homes" boost to show.
    const landlordPriorHtml = "";

    const shadowEval = (state.data && state.data.stats && state.data.stats.shadow_model_eval) || {};
    const shadowSignals = p.shadow_model_signals || [];
    const SHADOW_LEAD_REASON_TEXT = {
      address: "We couldn't pin down which house this is, so the licence check couldn't be completed.",
      register: "Our copy of the licence register is missing or older than the advert, so it can't settle this.",
      features: "The advert doesn't spell out how many people share, which the licence rules depend on.",
    };
    const shadowSignalsLine = shadowSignals.length ? `<div style="margin-top:4px;">What the model picked up: ${esc(shadowSignals.join(" · "))}</div>` : "";
    let mlBoxHtml = "";
    const shadowStrongEnough = p.shadow_model_prob != null
      ? Number(p.shadow_model_prob) >= 0.50
      : Number(p.evasion_score || 0) >= 50;
    if (p.shadow_hmo_role === "lead") {
      const reasons = (p.shadow_lead_reasons || []).map((r) => SHADOW_LEAD_REASON_TEXT[r]).filter(Boolean);
      const nAbove = shadowEval.n_labelled_above_threshold;
      const precAbove = shadowEval.precision_at_operating_threshold;
      const testLine = nAbove && precAbove != null
        ? `In testing, ${Math.round(precAbove * nAbove)} of ${nAbove} already-checked adverts scoring this high turned out to be unlicensed HMOs. That is a small sample.`
        : "";
      mlBoxHtml = `
        <div class="ml-shadow-box">
          <strong>Why this is listed: Shadow HMO model lead (${pct(p.shadow_model_prob)})</strong>
          <div style="margin-top:4px;">Our usual checks couldn't settle this one:</div>
          <ul class="ev-list">${reasons.map((r) => `<li>${esc(r)}</li>`).join("")}</ul>
          <div>So we scored the advert with the trained Shadow HMO model. It looks only at how the advert is written and priced, never at the address or the licence register. ${esc(testLine)}</div>
          ${shadowSignalsLine}
          <div style="margin-top:4px;">This is a lead for the council to check, not a finding about a particular house.</div>
        </div>
      `;
    } else if (p.shadow_hmo_role === "not_counted" && shadowStrongEnough) {
      mlBoxHtml = `
        <div class="ml-shadow-box">
          <strong>Shadow HMO pattern: also present, not counted.</strong>
          The evidence above already decides this property, so the advert's Shadow HMO pattern${p.shadow_model_prob != null ? ` (model score ${pct(p.shadow_model_prob)})` : ""} is not added on top of it.
        </div>
      `;
    } else if (p.shadow_model_prob != null && shadowStrongEnough && shadowSignals.length) {
      mlBoxHtml = `
        <div class="ml-shadow-box">
          <strong>Shadow HMO model score: ${pct(p.shadow_model_prob)}</strong>
          ${shadowSignalsLine}
        </div>
      `;
    }

    const sim = p.simultaneous_room_cluster;
    const simHtml = sim && sim.simultaneous_room_count >= 3 ? `
      <div class="ml-shadow-box">
        <strong>Co-Occurring Single-Room Cluster (${sim.simultaneous_room_count} rooms at same pin):</strong>
        Operator posted <strong>${sim.simultaneous_room_count}</strong> separate room adverts at the same coordinate cell within ${sim.simultaneous_window_days} days (${sim.simultaneous_hmo_tier === "mandatory_5plus" ? "5+ rooms — Mandatory HMO threshold" : "3–4 rooms — Additional HMO threshold"}). Exempt student halls/social housing excluded.
      </div>
    ` : "";

    const fa = p.floor_area_check;
    const faHtml = fa && (fa.advert_sqm != null || fa.matched_epc_sqm != null) ? `
      <div class="sv-summary-box">
        <strong>EPC Floor-Area Cross-Check:</strong>
        ${fa.matched_epc_sqm != null ? `Official EPC area <strong>${fa.matched_epc_sqm} m²</strong>` : ""}
        ${fa.advert_sqm != null ? `${fa.matched_epc_sqm != null ? " · " : ""}Advert states <strong>${fa.advert_sqm} m²</strong>` : ""}
        ${fa.area_per_bedroom_sqm != null ? ` · <strong>${fa.area_per_bedroom_sqm} m²/bedroom</strong> (${fa.overcrowding_risk === "statutory_below_6_51sqm" ? "below 6.51 m² statutory minimum!" : (fa.overcrowding_risk === "tight_subdivided_ratio" ? "compressed ratio incl. circulation" : "meets size floor")})` : ""}
      </div>
    ` : "";

    const ftt = p.ftt_precedent;
    const fttSafeUrl = ftt ? safeHttpUrl(ftt.url) : "";
    const fttHtml = ftt && ftt.case_ref ? `
      <div class="legal-defences-box">
        <strong>Historical FTT Tribunal Precedent on ${esc(ftt.match_level === "postcode" ? "This Postcode" : "This Street")} (${esc(ftt.case_ref)})</strong>
        <div>GOV.UK published a Rent Repayment Order tribunal decision${fttSafeUrl ? ` at <a href="${esc(fttSafeUrl)}" target="_blank" rel="noopener">${esc(ftt.title || ftt.case_ref)} ↗</a>` : ` (${esc(ftt.title || ftt.case_ref)})`} (${esc(ftt.public_timestamp || "recorded")}). Note: Historical tribunal precedent on this street/postcode — does not prove the same landlord owns this advert.</div>
      </div>
    ` : "";

    const legalDefencesHtml = whatWouldMakeItLegalHtml(p);

    // 2. Street View Verification Section (Prominent, matching original webapp)
    const svSectionHtml = buildStreetViewSectionHtml(p, dispAddr);
    const addr = addressBasis(p);

    // 3. When This Was Checked & Evidence Dates
    const regStatusLabel = {
      fresh: "Up to date when checked",
      aging: "Slightly aged when checked",
      old: "Older snapshot (3–6 months)",
      stale: "Too old (>180 days — licence checks paused)",
      missing: "No register loaded for this area",
    }[p.register_status] || "Unknown";

    const advertDays = p.advert_last_seen ? daysBetween(p.advert_last_seen) : null;
    // [label, value]: every date once, here only.
    const evidenceDateLines = [
      p.advert_last_seen ? ["Advert last seen on OpenRent", `${fmtDate(p.advert_last_seen)} (${advertDays === 0 ? "today" : advertDays + "d ago"})`] : null,
      [tier === "likely_illegal" ? `Classified ${tierLabel}` : "Flagged High Priority", `${fmtDate(p.detected_at)} (${detectedDays}d ago)`],
      ["Council register copy", p.register_snapshot_date ? `${fmtDate(p.register_snapshot_date)} (${regDaysToday}d old) · ${regStatusLabel}` : "None loaded for this area"],
      svDateStr ? [isSvMatched(p) ? (confirmBasis(p) === "number" ? "House number checked on Street View" : "Street View match confirmed") : "Street View photo check", svDateStr] : null,
    ].filter(Boolean);

    const caveatSince = p.advert_last_seen || p.detected_at;
    const caveatDays = p.advert_last_seen ? advertDays : detectedDays;
    const caveatHtml = caveatDays > 0
      ? `<div class="freshness-caveat"><strong>Things may have changed since ${fmtDate(caveatSince)}.</strong> ${p.advert_last_seen
          ? "The advert may no longer be listed; the finding describes the property as advertised then."
          : ""} A licence or EPC exemption may have been registered since: use <strong>Check It Yourself</strong> below to confirm live records.</div>`
      : "";

    // 4. Check It Yourself
    const regUrl = p.council_register_url || null;
    const isExactDoor = p.determined_postcode_type === "exact_door" && !(p.sv_verification && p.sv_verification.status === "refuted_wrong_uprn");
    const fullPc = isExactDoor
      ? (p.full_postcode || (isFullUkPostcode(p.epc_postcode) ? p.epc_postcode : (isFullUkPostcode(p.determined_postcode) ? p.determined_postcode : "")))
      : "";
    const regPostcode = fullPc || p.determined_postcode || p.postcode_outward || "";
    const buildRegisterLookup = (baseUrl, postcode) => {
      const pc = String(postcode || "").trim();
      if (/\/public-register\/?$/i.test(baseUrl)) {
        return {
          url: pc ? `${baseUrl}?search%5Bquery%5D=${encodeURIComponent(pc)}` : baseUrl,
          prefilled: Boolean(pc),
          kind: "Metastreet",
        };
      }
      if (/data\.leicester\.gov\.uk\/explore\/assets\/public-register-of-licenced-hmos/i.test(baseUrl)) {
        return {
          url: pc ? `${baseUrl}?q=${encodeURIComponent(pc)}` : baseUrl,
          prefilled: Boolean(pc),
          kind: "Leicester Open Data",
        };
      }
      return { url: baseUrl, prefilled: false, kind: "public register" };
    };
    const regLookup = regUrl ? buildRegisterLookup(regUrl, regPostcode) : null;
    const epcUrlSafe = safeHttpUrl(p.epc_url);
    const hasExactCert = Boolean(isExactDoor && p.epc_lmk_key && epcUrlSafe && epcUrlSafe.includes("/energy-certificate/"));
    const epcPostcodeUrl = fullPc
      ? `https://find-energy-certificate.service.gov.uk/find-a-certificate/search-by-postcode?postcode=${encodeURIComponent(fullPc)}`
      : "https://find-energy-certificate.service.gov.uk/find-a-certificate/type-of-property";
    const prsUrl = safeHttpUrl(p.prs_exemptions_url) || "https://www.view-energy-efficiency-exemptions.service.gov.uk/";
    const epcPrimaryHtml = hasExactCert
      ? `
          <a class="verify-link" href="${esc(epcUrlSafe)}" target="_blank" rel="noopener">
            <strong>Exact EPC Certificate (${esc(p.epc_current_band ? "Band " + p.epc_current_band : p.epc_lmk_key)}) ↗</strong>
            <span>${esc(p.epc_address || fullPc || "Certificate")} · Cert #${esc(p.epc_lmk_key)}</span>
          </a>
          ${fullPc ? `
            <a class="verify-link" href="${esc(epcPostcodeUrl)}" target="_blank" rel="noopener">
              <strong>All EPCs at ${esc(fullPc)} ↗</strong>
              <span>Prefilled GOV.UK postcode lookup</span>
            </a>
          ` : ""}
        `
      : `
          <a class="verify-link" href="${esc(epcPostcodeUrl)}" target="_blank" rel="noopener">
            <strong>Search EPCs (${esc(fullPc || "GOV.UK")}) ↗</strong>
            <span>${fullPc ? `Prefilled GOV.UK postcode page for ${esc(fullPc)}` : "Search energy certificates on GOV.UK"}</span>
          </a>
        `;

    const evListHtml = (p.evidence || []).map((e) => `<li>${esc(e)}</li>`).join("");

    const monthly = Number(p.rent_pcm) || 0;
    const annualRro = monthly ? `£${Math.round(monthly * 24).toLocaleString("en-GB")}` : "up to 24 months' rent";
    const showAddressSection = Boolean(
      (addr.bullets && addr.bullets.length)
      || (addr.links && addr.links.length)
      || addr.technical
      || svNoMatchNote(p)
      || p.sv_check_pending
      || (addr.key !== "confirmed" && addr.key !== "street")
    );

    const openrentCard = `
      <a class="verify-link" href="${esc(openrentLink)}" target="_blank" rel="noopener">
        <strong>OpenRent Advert #${esc(numId)} ↗</strong>
        <span>See original advert, photos &amp; rent</span>
      </a>`;
    const registerCard = regLookup ? `
      <a class="verify-link" href="${esc(regLookup.url)}" target="_blank" rel="noopener"${!regLookup.prefilled && regPostcode ? ` onclick="window.__openRegisterLookup(event, ${jsArg(regLookup.url)}, ${jsArg(regPostcode)}, ${jsArg(p.council)})"` : ""}>
        <strong>${esc(p.council)} HMO Register${regPostcode ? ` (${esc(regPostcode)})` : ""} ↗</strong>
        <span>${regLookup.prefilled
          ? `Prefilled ${esc(regLookup.kind)} lookup for ${esc(regPostcode)}`
          : (regPostcode
            ? `Copies ${esc(regPostcode)} &amp; opens live register`
            : `Check if licensed since ${fmtDate(p.register_snapshot_date || p.detected_at)}`)}</span>
      </a>` : "";
    const prsCard = `
      <a class="verify-link" href="${esc(prsUrl)}" target="_blank" rel="noopener" onclick="window.__openPrsExemptions(event, ${jsArg(prsUrl)}, ${jsArg(fullPc)})">
        <strong>EPC Exemptions Register${fullPc ? ` (${esc(fullPc)})` : ""} ↗</strong>
        <span>${fullPc ? `Copies ${esc(fullPc)} &amp; opens GOV.UK search` : "Check if an F/G exemption was registered"}</span>
      </a>`;
    const svLinkCard = safeHttpUrl(p.streetview_url) ? `
      <a class="verify-link" href="${esc(safeHttpUrl(p.streetview_url))}" target="_blank" rel="noopener">
        <strong>Google Street View ↗</strong>
        <span>Inspect the street &amp; building camera angle</span>
      </a>` : "";

    const topFinding = topFlag(p.calibrated_flags) || (p.calibrated_flags || [])[0] || null;
    const isMeesPrimary = Boolean(topFinding && topFinding.kind === "mees_breach");
    const epcSingleCard = hasExactCert
      ? `<a class="verify-link" href="${esc(epcUrlSafe)}" target="_blank" rel="noopener"><strong>Exact EPC Certificate (${esc(p.epc_current_band ? "Band " + p.epc_current_band : p.epc_lmk_key)}) ↗</strong><span>${esc(p.epc_address || fullPc || "Certificate")}</span></a>`
      : `<a class="verify-link" href="${esc(epcPostcodeUrl)}" target="_blank" rel="noopener"><strong>Search EPCs (${esc(fullPc || "GOV.UK")}) ↗</strong><span>${fullPc ? `Prefilled GOV.UK lookup for ${esc(fullPc)}` : "Search energy certificates on GOV.UK"}</span></a>`;

    const primaryVerifyCards = isMeesPrimary
      ? [openrentCard, epcSingleCard]
      : (registerCard ? [openrentCard, registerCard] : [openrentCard, epcSingleCard]);
    const secondaryVerifyCards = isMeesPrimary
      ? [prsCard, registerCard, svLinkCard].filter(Boolean)
      : [epcPrimaryHtml, prsCard, svLinkCard].filter(Boolean);
    const regCopyBlock = registerCopyHtml(p, regLookup);
    const hasSvPhotos = Boolean(svSectionHtml);

    panel.innerHTML = `
      <div class="dossier-header">
        <div>
          <h2>${esc(dispAddr)}</h2>
          <div class="dossier-subtitle">${esc(p.council)} · Postcode <strong>${esc(fullPc || p.determined_postcode || p.postcode_outward || "N/A")}</strong> · ${p.bedrooms || "?"} beds · ${monthly ? "£" + Math.round(monthly) + "/mo" : "Rent N/A"} · Alias <strong>${esc(p.agent_name)}</strong></div>
        </div>
        <div style="display:flex;gap:5px;flex-shrink:0;">
          <button type="button" class="btn btn-sm ${isSaved ? "active" : ""}" onclick="window.__toggleSave(${jsArg(p.listing_id)})">${isSaved ? "★ Saved" : "☆ Save"}</button>
          <button type="button" class="btn btn-sm" onclick="window.__copyShareLink(${jsArg(p.listing_id)})">Share</button>
          <button type="button" class="btn btn-sm dossier-close-tablet" onclick="window.__closeTabletDossier()" aria-label="Close property details">✕</button>
        </div>
      </div>

      <div class="verdict-callout tier-${tier}">
        <div class="verdict-callout-top">
          <span>${esc(evidenceStrengthLabel(p))} · ${esc(tierLabel)}</span>
        </div>
        <p>${esc(buildDossierTakeaway(p))}</p>
        <div class="proof-pills">${buildProofPills(p)}</div>
      </div>

      ${svSectionHtml}

      <div class="section-block">
        <span class="section-label">Check It Yourself</span>
        <div class="verify-grid">${primaryVerifyCards.join("")}</div>
        ${(secondaryVerifyCards.length || regCopyBlock) ? `
          <details class="method-breakdown">
            <summary>More official records (EPC, exemptions, Street View &amp; register copy)</summary>
            <div class="method-breakdown-body">
              ${secondaryVerifyCards.length ? `<div class="verify-grid">${secondaryVerifyCards.join("")}</div>` : ""}
              ${regCopyBlock}
            </div>
          </details>
        ` : ""}
      </div>

      <div class="section-block">
        <span class="section-label">Next Steps</span>
        <div class="next-steps-box">
          <p><strong>For tenants:</strong> If you live in an unlicensed HMO, you can apply for a Rent Repayment Order of up to 24 months' rent (up to about <strong>${esc(annualRro)}</strong> here) — check the live council register above or see <a href="https://england.shelter.org.uk/housing_advice/private_renting/houses_in_multiple_occupation_hmo" target="_blank" rel="noopener">Shelter's HMO guide ↗</a>.</p>
          <p><strong>For councils:</strong> Use OpenRent ref <code>#${esc(numId)}</code> under Renters' Rights Act 2025 investigatory powers to request exact landlord and address details (civil penalties up to £40,000).</p>
          <div class="next-steps-footer">
            <button type="button" class="btn btn-xs" onclick="window.__copyCaseSummary(${jsArg(p.listing_id)})">Copy council case summary</button>
            <button type="button" class="next-steps-link" onclick="window.__openCorrectionModal(${jsArg(p.listing_id)})">Landlord or agent? Report a licence or correction</button>
          </div>
        </div>
      </div>

      <details class="expand-box"${hasSvPhotos ? "" : " open"}>
        <summary>
          <span>Why this was flagged</span>
          <span class="chip">${esc(topFinding ? topFinding.label : "Details")}</span>
        </summary>
        <div class="expand-body">
          ${showAddressSection ? addressSectionHtml(p) : ""}
          ${activeRulesHtml}
          ${streetSvgHtml}
          ${landlordPriorHtml}
          ${simHtml}
          ${faHtml}
          ${fttHtml}
        </div>
      </details>

      <details class="expand-box">
        <summary>
          <span>Full Check Notes &amp; Legal Defences</span>
          <span></span>
        </summary>
        <div class="expand-body">
          <span class="section-label">What Would Make This Legal</span>
          ${legalDefencesHtml}
          ${mlBoxHtml}
          <span class="section-label">When This Was Checked</span>
          <div class="freshness-box">
            <div class="freshness-grid">
              ${evidenceDateLines.map(([label, val]) => `<div><div class="freshness-label">${esc(label)}</div><div class="freshness-val">${esc(val)}</div></div>`).join("")}
            </div>
            ${caveatHtml}
          </div>
          ${(p.evasion_signals && p.evasion_signals.length) || evListHtml || p.listing_id ? `
            <details class="method-breakdown">
              <summary>Raw automated check log &amp; archive metadata</summary>
              <div class="method-breakdown-body">
                ${p.evasion_signals && p.evasion_signals.length ? `<div><strong>Hidden-HMO clues (${p.evasion_score}/100${p.shadow_hmo_role === "not_counted" ? ", not counted" : ""}):</strong><ul class="ev-list">${p.evasion_signals.map((s) => `<li>${esc(s)}</li>`).join("")}</ul></div>` : ""}
                ${evListHtml ? `<div><strong>Automated check log:</strong><ul class="ev-list">${evListHtml}</ul></div>` : ""}
                <div style="font-size:0.75rem;color:var(--text-2);">ID: <code>${esc(p.listing_id)}</code> · Coords: ${p.lat}, ${p.lng} · Pin accuracy: ±${p.uncertainty_radius_m || "?"}m${p.evidence_sha256 ? ` · Evidence SHA-256: <code title="${esc(p.evidence_sha256)}">${esc(String(p.evidence_sha256).slice(0, 12))}</code> <button type="button" class="btn btn-xs btn-copy-inline" onclick="window.__copyText(${jsArg(p.evidence_sha256)}, 'Full SHA-256 hash copied.')">Copy hash</button>${p.evidence_archived_at ? ` (archived ${esc(fmtDate(p.evidence_archived_at))})` : ""}` : ""}</div>
              </div>
            </details>
          ` : ""}
        </div>
      </details>
    `;
    const svDetails = panel.querySelector(".sv-section-card");
    if (svDetails) svDetails.addEventListener("toggle", syncSvRay);
    syncSvRay();
  }

  function selectProperty(listingId, flyTo, switchMobile, preserveFocus = false) {
    const p = ((state.data && state.data.properties) || []).find((x) => x.listing_id === listingId);
    if (!p) return;
    state.selectedId = listingId;
    state.selectedAgent = p.agent_name && p.agent_name !== "Unattributed Agent" ? p.agent_name : null;
    updateUrlParams(p.listing_id, state.selectedAgent);

    renderDossier(p);
    const dossierEl = document.getElementById("dossier-panel");
    if (dossierEl) dossierEl.scrollTop = 0;
    renderPropertiesView({ preserveFocusId: preserveFocus ? listingId : null });
    if (switchMobile && window.innerWidth <= 860) {
      setMobileTab("dossier");
    } else if (window.innerWidth <= 1120 && window.innerWidth > 860) {
      const ws = document.getElementById("view-properties");
      if (ws) ws.classList.add("tablet-dossier-open");
    }

    if (flyTo && state.view === "properties") {
      // A hidden map (phone layout, list or details tab showing) has no size, and
      // Leaflet's flyTo throws on a zero-size map; move it when it's next shown.
      if (mapIsVisible()) {
        focusMapOn(p, true);
      } else {
        state.pendingMapFocus = p.listing_id;
      }
    }
  }

  function mapIsVisible() {
    const el = map.getContainer();
    return el.offsetWidth > 0 && el.offsetHeight > 0;
  }

  function focusMapOn(p, animate) {
    try {
      const zoom = Math.max(map.getZoom(), 16);
      if (animate) map.flyTo([p.lat, p.lng], zoom, { duration: 0.55 });
      else map.setView([p.lat, p.lng], zoom, { animate: false });
    } catch (e) {
      console.warn("Map move skipped", e);
      return;
    }
    setTimeout(() => {
      if (markerById[p.listing_id]) markerById[p.listing_id].openPopup();
    }, animate ? 420 : 60);
  }

  function updateUrlParams(listingId, agentName) {
    try {
      const url = new URL(window.location.href);
      const setOrDel = (k, v, def) => {
        if (v && v !== def) url.searchParams.set(k, v);
        else url.searchParams.delete(k);
      };
      setOrDel("listing", listingId, null);
      setOrDel("landlord", agentName && agentName !== "Unattributed Agent" ? agentName : null, null);
      setOrDel("tier", state.tier, "ALL");
      setOrDel("council", state.council, "ALL");
      setOrDel("rule", state.rule, "ALL");
      setOrDel("sort", state.sortBy, "illegal_first");
      setOrDel("sv", state.svOnly ? "1" : "", "");
      setOrDel("svChecked", state.svCheckedOnly ? "1" : "", "");
      setOrDel("q", state.search.trim(), "");
      window.history.replaceState({}, "", url.toString());
    } catch {}
  }

  function renderLandlordsView() {
    const propsByAgent = {};
    ((state.data && state.data.properties) || []).forEach((p) => {
      if (p.agent_name && p.agent_name !== "Unattributed Agent") {
        (propsByAgent[p.agent_name] = propsByAgent[p.agent_name] || []).push(p);
      }
    });

    const landlords = ((state.data && state.data.landlords) || [])
      .map((l) => {
        const active = propsByAgent[l.agent_name] || [];
        return {
          ...l,
          n_properties: active.length,
          n_likely_illegal: active.filter((x) => x.verdict_tier === "likely_illegal").length,
          n_high_priority: active.filter((x) => x.verdict_tier === "high_priority").length,
          councils: Array.from(new Set(active.map((x) => x.council).filter((c) => c && c !== "Unresolved"))).sort(),
        };
      })
      .filter((l) => l.n_properties >= 2)
      .sort((a, b) => (b.n_likely_illegal - a.n_likely_illegal) || (b.n_high_priority - a.n_high_priority) || (b.n_properties - a.n_properties));

    const totalRoll = landlords.reduce((acc, l) => acc + (Number(l.annual_rent_roll) || 0), 0);
    document.getElementById("landlord-kpis").innerHTML = `
      <div class="kpi-box"><strong>${landlords.length}</strong>Repeat Landlords</div>
      <div class="kpi-box"><strong>${landlords.reduce((acc, l) => acc + l.n_properties, 0)}</strong>Flagged Homes</div>
      <div class="kpi-box" title="The adverts' own rents over a year: a room advert's rent is one room's, not the house's"><strong>£${(totalRoll / 1e3).toFixed(0)}k</strong>Advertised rent a year</div>
    `;

    const q = (document.getElementById("input-landlord-search").value || "").trim().toLowerCase();
    const multiOnly = document.getElementById("chk-multi-council").checked;
    const filtered = landlords.filter((l) => {
      if (multiOnly && l.councils.length < 2) return false;
      if (q) {
        const hay = `${l.agent_name} ${l.councils.join(" ")}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    const grid = document.getElementById("landlords-grid");
    grid.innerHTML = filtered.map((l) => `
      <div class="landlord-card">
        <div class="card-top">
          <div>
            <div class="card-title">${esc(l.agent_name)}</div>
            <div class="card-sub">${l.n_properties} alerts · ${l.n_streets} streets · ${l.councils.length} council(s)</div>
          </div>
          ${l.n_likely_illegal > 0 ? `<span class="verdict-badge verdict-likely_illegal">${l.n_likely_illegal} Likely Illegal</span>` : `<span class="verdict-badge verdict-high_priority">${l.n_high_priority} High Priority</span>`}
        </div>
        <div class="chips-row" style="margin-top:8px;">
          ${l.councils.length >= 2 ? `<span class="chip purple">Cross-Council (${Math.round(l.max_span_km || 0)} km)</span>` : ""}
          <span class="chip" title="The adverts' own rents over a year: a room advert's rent is one room's">£${Math.round(l.annual_rent_roll || 0).toLocaleString("en-GB")}/yr advertised</span>
          <span class="chip">${l.avg_bedrooms || "?"} avg beds</span>
        </div>
        <div class="card-sub" style="margin-top:7px;">Councils: ${esc(l.councils.join(", "))}</div>
        <div style="margin-top:10px;">
          <button type="button" class="btn btn-sm" onclick="window.__filterLandlord(${jsArg(l.agent_name)})">Show on Map →</button>
        </div>
      </div>
    `).join("") || `<div class="loading-state">No repeat landlord aliases match this filter.</div>`;
  }

  // How complete our copy of a register is, as measured (register_quality): the council's own
  // count of HMO licences, and gaps in the licences' issue dates.
  function completenessLine(c) {
    if (!c || c.mandatory == null) return "";
    const parts = [];
    if (c.official != null && c.official_licensed) parts.push(`council reports ${Number(c.official_licensed).toLocaleString("en-GB")} HMO licences`);
    const d = c.dates_hmo || c.dates_all;
    if (d) {
      const lag = d.missing_recent ? `, about ${d.missing_recent} recent licences missing` : "";
      parts.push(`issuing at its normal rate up to ${fmtDate(d.currency_date)}${lag}`);
    }
    return `<div class="card-sub">Holds about <strong>${Math.round(c.mandatory * 100)}%</strong> of its HMO licences${parts.length ? ` (${parts.join("; ")})` : ""}</div>`;
  }

  // About tab: the latest audit (backend/scripts/run_audits.py writes audits.json), as
  // one card per test grouped by the question it answers.
  let auditsLoaded = false;
  function renderAudits() {
    if (auditsLoaded) return;
    auditsLoaded = true;
    const host = document.getElementById("audit-cards");
    if (!host) return;
    window.LRApi.audits()
      .then((s) => {
        const meta = document.getElementById("aud-meta");
        const cards = s.cards || [];
        const fails = Number(s.failures || 0);
        const passed = cards.filter((c) => c.status === "pass").length;
        const watched = cards.filter((c) => c.status === "watch").length;
        if (meta && s.generated) meta.textContent = `Latest run: ${fmtDate(s.generated.slice(0, 10))}, ${Number(s.n_adverts || 0).toLocaleString("en-GB")} adverts, ${fails ? `${fails} failing` : "all limits met"}.`;
        const sc = document.getElementById("audit-scorecard");
        if (sc) {
          sc.classList.toggle("has-fails", fails > 0);
          sc.innerHTML = `
            <div><strong>${fails ? `⚠ ${fails} publish-gate check${fails === 1 ? "" : "s"} failing` : "✓ All automated publish gates passed"}</strong>${s.generated ? ` · Checked ${fmtDate(s.generated.slice(0, 10))} across ${Number(s.n_adverts || 0).toLocaleString("en-GB")} adverts` : ""}</div>
            <div class="audit-scorecard-stats">
              <span class="chip fresh">${passed} passed</span>
              ${watched ? `<span class="chip">${watched} watch</span>` : ""}
              ${fails ? `<span class="chip stale-red">${fails} failed</span>` : ""}
            </div>`;
        }
        const cntChip = document.getElementById("audit-count-chip");
        if (cntChip) cntChip.textContent = `${cards.length} tests`;
        const status = { pass: ["Pass", "fresh"], watch: ["Watch", "aging"], fail: ["Fail", "stale-red"] };
        const tone = { accent: "var(--accent)", muted: "var(--muted-border)", illegal: "var(--illegal)", priority: "var(--priority)", ok: "var(--ok)" };
        const bars = (bs) => {
          if (!bs.length) return "";
          const max = Math.max(...bs.map((b) => b.value), 1e-9);
          return `<div class="aud-bars">${bs.map((b) => `
            <div class="aud-bar"><span class="aud-bar-lab" title="${esc(b.label)}">${esc(b.label)}</span>
              <span class="aud-bar-track"><span class="aud-bar-fill" style="width:${b.value <= 0 ? 0 : Math.max(1.5, (b.value / max) * 100).toFixed(1)}%;background:${tone[b.tone] || tone.accent}"></span></span>
              <span class="aud-bar-val">${esc(b.display)}</span></div>`).join("")}</div>`;
        };
        const items = (is) => is.length ? `<ul class="aud-items">${is.map((i) => i.tested === false
          ? `<li class="untested"><span>–</span> ${esc(i.label)} <em>not tested</em></li>`
          : i.display_only
            ? `<li class="${i.ok ? "ok" : "bad"}"><span>${i.ok ? "✓" : "✗"}</span> ${esc(i.label)}</li>`
            : `<li class="${i.ok ? "ok" : "bad"}"><span>${i.ok ? "✓" : "✗"}</span> ${esc(i.label)} <em>${i.hits} of ${Number(i.n).toLocaleString("en-GB")}</em></li>`).join("")}</ul>` : "";
        const groups = [];
        (s.cards || []).forEach((c) => {
          let g = groups.find((x) => x.name === c.group);
          if (!g) { g = { name: c.group, cards: [] }; groups.push(g); }
          g.cards.push(c);
        });
        host.innerHTML = groups.map((g) => `
          <h4 class="aud-group">${esc(g.name)}</h4>
          <div class="sg-tests">${g.cards.map((c) => {
            const [st, cls] = status[c.status] || status.watch;
            const resTxt = String(c.result || "").replace(
              /The rule-breached scores take only 0 distinct values across 0 findings; the commonest are \.\s*Each is a fixed value for one kind of evidence in the advert/g,
              "The rule-breached scores come from a few fixed values set by hand for each kind of evidence in the advert"
            );
            return `<div class="sg-test">
              <div class="sg-test-head"><h4>${esc(c.title)}</h4><span class="aud-chips">${c.gate ? '<span class="chip stale">Stops publishing</span>' : ""}<span class="chip ${cls}">${st}</span></span></div>
              <p class="aud-q">${esc(c.question)}</p>
              ${bars(c.bars || [])}${items(c.items || [])}
              <p class="sg-test-result"><strong>Found:</strong> ${esc(resTxt)}</p>
              <details class="aud-how"><summary>How it's tested</summary><p class="sg-test-how">${esc(c.how)}</p><p class="sg-test-how"><strong>Rule:</strong> ${esc(c.rule)}</p></details>
            </div>`;
          }).join("")}</div>`).join("");
      })
      .catch(() => {
        auditsLoaded = false;
        host.innerHTML = `<div class="loading-state">Couldn't load the test results.</div>`;
      });
  }

  // About tab: screening funnel from scanned adverts to published alerts.
  function renderAboutFunnel() {
    renderAudits();
    const st = (state.data && state.data.stats) || {};
    const updEl = document.getElementById("sg-updated");
    if (updEl && state.data && state.data.generated_at) {
      updEl.textContent = `Last updated ${state.data.generated_at}.`;
    }
    const srcEl = document.getElementById("sg-sources");
    if (srcEl) {
      const cov = st.authority_coverage || {};
      const covPctDisp = cov.active_effective_hmo_coverage_pct != null ? cov.active_effective_hmo_coverage_pct : cov.hmo_coverage_pct;
      const hmoLicDisp = cov.hmo_licences_indexed != null ? cov.hmo_licences_indexed : cov.total_licences_indexed;
      const covLine = cov.indexed_councils
        ? `Live coverage: <strong>${cov.indexed_councils} of ${cov.total_ew_authorities || 318}</strong> England &amp; Wales councils (${covPctDisp || "—"}% active indexed E&amp;W HMOs; ${Number(hmoLicDisp || 0).toLocaleString("en-GB")} HMO licences indexed). `
        : "";
      srcEl.innerHTML = covLine +
        `Official sources: ` +
        `<a href="https://www.gov.uk/government/statistical-data-sets/local-authority-housing-statistics-data-returns-for-2024-to-2025" target="_blank" rel="noopener">MHCLG LAHS 2024–25</a> · ` +
        `<a href="https://statswales.gov.wales/" target="_blank" rel="noopener">StatsWales 2024–25</a> · ` +
        `<a href="https://epc.opendatacommunities.org/" target="_blank" rel="noopener">GOV.UK EPC Register</a> · ` +
        `<a href="https://www.view-energy-efficiency-exemptions.service.gov.uk/" target="_blank" rel="noopener">GOV.UK PRS Exemptions</a> · ` +
        `<a href="https://www.ordnancesurvey.co.uk/products/os-open-uprn" target="_blank" rel="noopener">OS Open UPRN</a>.`;
    }
    const el = document.getElementById("sg-funnel");
    if (!el) return;
    const published = ((state.data && state.data.properties) || []).length || Number(st.flagged_properties || 0);
    const heldList = state.data && state.data.held_back;
    const flaggedTotal = heldList
      ? published + heldList.length
      : published + Number(st.excluded_low_or_refuted || 0);
    const steps = [
      ["Adverts scanned", Number(st.total_listings_audited || 0), "checked in latest run", "accent"],
      ["Flagged by a check", flaggedTotal, "before confidence & register filters", "priority"],
      ["Published", published, "High Priority or Likely Illegal", "illegal"],
      ["Likely Illegal", Number(st.likely_illegal || 0), "50%+ on a legal finding, house or street settled", "illegal"],
    ];
    const max = Math.log10(Math.max(10, steps[0][1]));
    el.innerHTML = steps.map(([label, n, sub, tone], i) => {
      const w = Math.max(6, (Math.log10(Math.max(1, n)) / max) * 100);
      return `<div class="sg-step">
        <div class="sg-step-bar sg-tone-${tone}" style="width:${w.toFixed(1)}%"><strong>${n.toLocaleString("en-GB")}</strong></div>
        <div class="sg-step-label"><span>${label}</span><small>${sub}</small></div>
      </div>${i < steps.length - 1 ? '<div class="sg-step-arrow">↓</div>' : ""}`;
    }).join("");
  }

  function renderCouncilsView() {
    const regs = (state.data && state.data.registers) || [];
    const cov = (state.data && state.data.stats && state.data.stats.authority_coverage) || {};
    const totalEw = Number(cov.total_ew_authorities || 318);
    const engTotal = Number(cov.england_housing_authorities || 296);
    const walesTotal = Number(cov.wales_housing_authorities || 22);
    const totalEwHmos = Number(cov.total_ew_expected_hmos || 0);
    const engHmos = Number(cov.england_expected_hmos || 0);
    const walesHmos = Number(cov.wales_expected_hmos || 0);
    const hmoSource = cov.hmo_stock_source || "MHCLG LAHS 2024-25 (England) & StatsWales 2024-25 (Wales)";

    let activeToday = 0;
    let staleToday = 0;
    let totalHmoLicences = 0;
    let activeEffHmos = 0;
    let staleEffHmos = 0;
    let partialGapHmos = 0;
    let totalIndexedCouncilHmos = 0;
    const activeSegments = [];
    const partialSegments = [];
    const staleSegments = [];
    const segLookup = {};

    const scrape = (state.data && state.data.stats && state.data.stats.scrape_coverage) || null;
    const scrapedByCouncil = {};
    ((scrape && scrape.by_council) || []).forEach((c) => { scrapedByCouncil[c.council] = Number(c.n_listings || 0); });

    const regRowsData = regs.map((r) => {
      const ageToday = daysBetween(r.snapshot_date);
      const stale = ageToday != null && ageToday > 180;
      const expectedHmos = Number(r.expected_hmos || 0);
      const hmoLicences = Number(r.n_hmo_licences != null ? r.n_hmo_licences : (r.n_licences || 0));
      const allLicences = Number(r.n_licences || 0);
      const compRaw = r.completeness && r.completeness.mandatory != null
        ? Math.max(0, Math.min(1, Number(r.completeness.mandatory)))
        : 1.0;
      const officialLicensed = (r.completeness && r.completeness.official_licensed) || null;
      const effHmos = Math.round(expectedHmos * compRaw);
      const gapHmos = Math.max(0, expectedHmos - effHmos);
      const baseSeg = {
        council: r.council,
        totalCouncilHmos: expectedHmos,
        comp: compRaw,
        officialLicensed,
        licences: hmoLicences,
        snapshotDate: r.snapshot_date,
        ageToday,
        stale,
      };
      if (stale) {
        staleToday += 1;
        staleEffHmos += effHmos;
        const staleSeg = { ...baseSeg, kind: "stale", hmos: effHmos };
        staleSegments.push(staleSeg);
        segLookup[`stale:${r.council}`] = staleSeg;
      } else {
        activeToday += 1;
        activeEffHmos += effHmos;
        const actSeg = { ...baseSeg, kind: "active", hmos: effHmos };
        activeSegments.push(actSeg);
        segLookup[`active:${r.council}`] = actSeg;
      }
      if (gapHmos > 0) {
        partialGapHmos += gapHmos;
        const partSeg = { ...baseSeg, kind: "partial", hmos: gapHmos };
        partialSegments.push(partSeg);
        segLookup[`partial:${r.council}`] = partSeg;
      }
      totalIndexedCouncilHmos += expectedHmos;
      totalHmoLicences += hmoLicences;
      const selNote = allLicences > hmoLicences ? ` (${allLicences.toLocaleString("en-GB")} incl. selective)` : "";
      const shareStr = totalEwHmos > 0 && expectedHmos > 0
        ? ` · ~${expectedHmos.toLocaleString("en-GB")} expected HMOs (${((expectedHmos / totalEwHmos) * 100).toFixed(1)}% of E&amp;W)`
        : "";
      const scrapedCount = scrapedByCouncil[r.council] || 0;
      return {
        council: r.council,
        ageToday: ageToday == null ? 9999 : ageToday,
        hmoLicences,
        compRaw,
        scrapedCount,
        html: `
        <div class="row-card">
          <div>
            <strong>${esc(r.council)}</strong>
            <div class="card-sub">Export date: ${fmtDate(r.snapshot_date)} (${ageToday}d old today) · ${hmoLicences.toLocaleString("en-GB")} HMO licences${selNote}${shareStr}${scrape ? ` · ${scrapedCount.toLocaleString("en-GB")} OpenRent adverts scraped` : ""}</div>
            ${completenessLine(r.completeness)}
          </div>
          <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
            <span class="chip ${stale ? "stale" : "fresh"}">${stale ? "Paused (>180d)" : "Active"}</span>
            ${safeHttpUrl(r.register_url) ? `<a class="btn btn-xs" href="${esc(safeHttpUrl(r.register_url))}" target="_blank" rel="noopener">Register ↗</a>` : ""}
            ${r.table_path ? `<button type="button" class="btn btn-xs" onclick="window.__openRegister(${jsArg(r.council)}, '')">Our copy</button>` : ""}
            <button type="button" class="btn btn-xs" onclick="window.__filterCouncil(${jsArg(r.council)})">Filter</button>
          </div>
        </div>
      `,
      };
    });
    state.councilRowsData = regRowsData;

    const covPct = ((regs.length / Math.max(1, totalEw)) * 100).toFixed(1);
    const activeBarPct = ((activeToday / Math.max(1, totalEw)) * 100).toFixed(2);
    const staleBarPct = ((staleToday / Math.max(1, totalEw)) * 100).toFixed(2);

    const hmoWeighted = totalEwHmos > 0 && totalIndexedCouncilHmos > 0;
    const activeEffPct = hmoWeighted ? ((activeEffHmos / totalEwHmos) * 100).toFixed(1) : activeBarPct;
    const staleEffPct = hmoWeighted ? ((staleEffHmos / totalEwHmos) * 100).toFixed(1) : staleBarPct;
    const partialGapPct = hmoWeighted ? ((partialGapHmos / totalEwHmos) * 100).toFixed(1) : "0.0";
    const unfilledHmos = Math.max(0, totalEwHmos - totalIndexedCouncilHmos);
    const unfilledPct = hmoWeighted ? ((unfilledHmos / totalEwHmos) * 100).toFixed(1) : (100 - Number(covPct)).toFixed(1);

    activeSegments.sort((a, b) => b.hmos - a.hmos);
    partialSegments.sort((a, b) => b.hmos - a.hmos);
    staleSegments.sort((a, b) => b.hmos - a.hmos);

    function renderGroup(groupName, list, totalPctStr) {
      const valid = list.filter((s) => s.hmos > 0);
      if (!valid.length) return "";
      const groupSumHmos = valid.reduce((a, b) => a + b.hmos, 0);
      const groupPct = (groupSumHmos / totalEwHmos) * 100;
      const cls = groupName === "stale"
        ? "coverage-bar-stale"
        : (groupName === "partial" ? "coverage-bar-partial" : "coverage-bar-active");
      const labelPrefix = groupName === "stale" ? "Stale" : (groupName === "partial" ? "Partial gap" : "Active");
      const segsHtml = valid.map((seg) => {
        const relPct = (seg.hmos / groupSumHmos) * 100;
        return `<div class="${cls} coverage-bar-seg" data-group="${groupName}" data-council="${esc(seg.council)}" tabindex="0" style="width:${relPct.toFixed(3)}%"></div>`;
      }).join("");
      return `<div class="coverage-bar-group" data-group="${groupName}" style="width:${groupPct.toFixed(3)}%" aria-label="${labelPrefix} (${totalPctStr}%)">${segsHtml}</div>`;
    }

    const barHtml = hmoWeighted
      ? renderGroup("active", activeSegments, activeEffPct)
        + renderGroup("partial", partialSegments, partialGapPct)
        + renderGroup("stale", staleSegments, staleEffPct)
      : `<div class="coverage-bar-group" data-group="active" style="width:${activeBarPct}%"><div class="coverage-bar-active" style="width:100%"></div></div><div class="coverage-bar-group" data-group="stale" style="width:${staleBarPct}%"><div class="coverage-bar-stale" style="width:100%"></div></div>`;

    document.getElementById("coverage-kpis").innerHTML = `
      <div class="kpi-box"><strong>${hmoWeighted ? activeEffPct + "%" : regs.length + " / " + totalEw}</strong>${hmoWeighted ? `Active E&amp;W HMOs Indexed (${regs.length}/${totalEw} councils)` : `Authorities Indexed (${covPct}%)`}</div>
      <div class="kpi-box"><strong>${activeToday}</strong>Active (&le;180d · ${hmoWeighted ? activeEffPct + "% of HMOs" : "today"})</div>
      <div class="kpi-box"><strong>${staleToday}</strong>Stale (&gt;180d · ${hmoWeighted ? staleEffPct + "% of HMOs" : "today"})</div>
      <div class="kpi-box"><strong>${totalHmoLicences.toLocaleString("en-GB")}</strong>HMO Licences Indexed</div>
    `;

    document.getElementById("coverage-banner").innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
        <strong>England &amp; Wales Local Housing Authority Coverage: ${hmoWeighted ? `${activeEffPct}% active indexed (${activeEffHmos.toLocaleString("en-GB")} of ${totalEwHmos.toLocaleString("en-GB")} expected HMOs)` : `${regs.length} of ${totalEw} authorities (${covPct}%)`}</strong>
        <span class="card-sub">${hmoWeighted ? `${regs.length} of ${totalEw} authorities · England ${engHmos.toLocaleString("en-GB")} + Wales ${walesHmos.toLocaleString("en-GB")} expected HMOs` : `${engTotal} English districts/unitaries + ${walesTotal} Welsh authorities`}</span>
      </div>
      <div class="coverage-bar-wrap" id="coverage-bar-wrap">
        <div class="coverage-bar-track" aria-label="Indexed HMO register coverage weighted by expected HMOs and completeness">
          ${barHtml}
        </div>
        <div class="coverage-popover hidden" id="coverage-popover" role="tooltip"></div>
      </div>
      <div class="card-sub">
        ${hmoWeighted
          ? `Weighted by expected HMOs per authority (${esc(hmoSource)}) and adjusted for measured register completeness. Hover or tap any bar segment to inspect that authority. Green: ${activeToday} active registers (~${activeEffHmos.toLocaleString("en-GB")} HMOs, ${activeEffPct}%) · Grey: known partial register shortfall (~${partialGapHmos.toLocaleString("en-GB")} HMOs, ${partialGapPct}%) · Red: ${staleToday} stale &gt;180d (~${staleEffHmos.toLocaleString("en-GB")} HMOs, ${staleEffPct}%) · Unfilled: ${totalEw - regs.length} authorities not yet indexed (~${unfilledHmos.toLocaleString("en-GB")} HMOs, ${unfilledPct}%).`
          : `Green: ${activeToday} active registers within 180 days · Red: ${staleToday} stale registers paused today (&gt;180 days) · Unfilled (${totalEw - regs.length} authorities): not yet indexed.`}
      </div>
      ${scrapeCoverageHtml(scrape, regs)}
    `;

    const wrap = document.getElementById("coverage-bar-wrap");
    const pop = document.getElementById("coverage-popover");
    if (wrap && pop) {
      const hidePop = () => pop.classList.add("hidden");
      const showAuthority = (segEl) => {
        const key = segEl ? `${segEl.dataset.group}:${segEl.dataset.council}` : "";
        const seg = segLookup[key];
        if (!seg) {
          hidePop();
          return;
        }
        const compPct = Math.round(seg.comp * 100);
        const gapPct = Math.max(0, 100 - compPct);
        const ewShare = totalEwHmos > 0 && seg.hmos > 0
          ? `${((seg.hmos / totalEwHmos) * 100).toFixed(1)}% of E&amp;W HMOs`
          : "";
        let badgeCls = "fresh";
        let badgeText = `Active (${compPct}% complete)`;
        let line1 = `~${seg.hmos.toLocaleString("en-GB")} of ${seg.totalCouncilHmos.toLocaleString("en-GB")} expected HMOs covered${ewShare ? ` · ${ewShare}` : ""}`;
        if (seg.kind === "partial") {
          badgeCls = "partial";
          badgeText = `Partial gap (${gapPct}% unindexed)`;
          line1 = `~${seg.hmos.toLocaleString("en-GB")} of ${seg.totalCouncilHmos.toLocaleString("en-GB")} expected HMOs missing from copy${ewShare ? ` · ${ewShare}` : ""}`;
        } else if (seg.kind === "stale") {
          badgeCls = "stale-red";
          badgeText = `Stale (&gt;180d · ${compPct}% complete)`;
          line1 = `~${seg.hmos.toLocaleString("en-GB")} of ${seg.totalCouncilHmos.toLocaleString("en-GB")} expected HMOs paused${ewShare ? ` · ${ewShare}` : ""}`;
        }
        const officialPart = seg.officialLicensed
          ? ` vs ${Number(seg.officialLicensed).toLocaleString("en-GB")} official mandatory`
          : "";
        pop.innerHTML = `
          <div class="coverage-pop-head">
            <strong>${esc(seg.council)}</strong>
            <span class="chip ${badgeCls}">${badgeText}</span>
          </div>
          <div class="coverage-pop-meta">
            <span>${line1}</span>
            <span>${seg.licences.toLocaleString("en-GB")} HMO licences indexed${officialPart} · Exported ${fmtDate(seg.snapshotDate)} (${seg.ageToday}d old)</span>
          </div>
        `;
        placeBarPopover(wrap, pop, segEl);
      };
      let activeKey = null;
      const onHover = (e) => {
        const segEl = e.target.closest && e.target.closest(".coverage-bar-seg");
        if (!segEl) {
          hidePop();
          activeKey = null;
          return;
        }
        activeKey = `${segEl.dataset.group}:${segEl.dataset.council}`;
        showAuthority(segEl);
      };
      wrap.addEventListener("mousemove", onHover);
      wrap.addEventListener("focusin", onHover);
      wrap.addEventListener("click", (e) => {
        const segEl = e.target.closest && e.target.closest(".coverage-bar-seg");
        if (!segEl) { hidePop(); activeKey = null; return; }
        const key = `${segEl.dataset.group}:${segEl.dataset.council}`;
        if (!pop.classList.contains("hidden") && activeKey === key) {
          hidePop();
          activeKey = null;
        } else {
          activeKey = key;
          showAuthority(segEl);
        }
      });
      wrap.addEventListener("mouseleave", () => { hidePop(); activeKey = null; });
      wrap.addEventListener("focusout", (e) => {
        if (!wrap.contains(e.relatedTarget)) { hidePop(); activeKey = null; }
      });
      document.addEventListener("click", (e) => {
        if (!wrap.contains(e.target)) { hidePop(); activeKey = null; }
      });
    }

    bindScrapeCoveragePopover(scrape, regs);
    renderRegistersList();
  }

  function renderRegistersList() {
    const rows = (state.councilRowsData || []).slice();
    const q = (state.councilSearch || "").trim().toLowerCase();
    const sortBy = state.councilSort || "name";
    const filtered = q ? rows.filter((r) => r.council.toLowerCase().includes(q)) : rows;
    filtered.sort((a, b) => {
      if (sortBy === "freshest") return a.ageToday - b.ageToday;
      if (sortBy === "licences_desc") return b.hmoLicences - a.hmoLicences;
      if (sortBy === "completeness_desc") return b.compRaw - a.compRaw;
      if (sortBy === "scraped_desc") return b.scrapedCount - a.scrapedCount;
      return a.council.localeCompare(b.council);
    });
    document.getElementById("registers-list").innerHTML = filtered.map((r) => r.html).join("")
      || `<div class="loading-state">No indexed councils match “${esc(state.councilSearch)}”.</div>`;
  }

  function placeBarPopover(wrap, pop, segEl) {
    pop.classList.remove("hidden");
    const wrapRect = wrap.getBoundingClientRect();
    const segRect = segEl.getBoundingClientRect();
    const left = Math.max(
      0,
      Math.min(
        segRect.left - wrapRect.left + segRect.width / 2 - pop.offsetWidth / 2,
        Math.max(0, wrapRect.width - pop.offsetWidth),
      ),
    );
    pop.style.left = `${left.toFixed(1)}px`;
  }

  // Where the OpenRent scraper's adverts land, one segment per council, sized by adverts
  // scraped. Blue: the council's register is indexed, so its adverts can be checked.
  // Grey: no register yet. The empty end is adverts whose council couldn't be placed.
  function scrapeCoverageHtml(scrape, regs) {
    if (!scrape || !scrape.total_listings) return "";
    const total = Number(scrape.total_listings);
    const indexed = new Set(regs.map((r) => r.council));
    const segs = (scrape.by_council || []).filter((c) => c.n_listings > 0);
    const withReg = segs.filter((c) => indexed.has(c.council));
    const noReg = segs.filter((c) => !indexed.has(c.council));
    const sum = (list) => list.reduce((a, c) => a + Number(c.n_listings), 0);
    const nWith = sum(withReg);
    const nNo = sum(noReg);
    const nUnres = Number(scrape.unresolved_listings || 0);
    const pct = (n) => ((n / total) * 100).toFixed(1);
    const seg = (c, cls) =>
      `<div class="${cls} coverage-bar-seg" data-council="${esc(c.council)}" tabindex="0" style="width:${((c.n_listings / total) * 100).toFixed(3)}%"></div>`;
    const bar = withReg.map((c) => seg(c, "coverage-bar-scraped")).join("") + noReg.map((c) => seg(c, "coverage-bar-partial")).join("");
    return `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-top:14px;">
        <strong>OpenRent Scraping Coverage by Council: ${pct(nWith)}% of ${total.toLocaleString("en-GB")} adverts in councils with an indexed register</strong>
        <span class="card-sub">${segs.length} councils · ${withReg.length} with a register</span>
      </div>
      <div class="coverage-bar-wrap" id="scrape-bar-wrap">
        <div class="coverage-bar-track" aria-label="OpenRent adverts scraped, by council">${bar}</div>
        <div class="coverage-popover hidden" id="scrape-popover" role="tooltip"></div>
      </div>
      <div class="card-sub">
        Each segment is one council, sized by the adverts scraped there. Hover or tap a segment to inspect it.
        Blue: ${withReg.length} councils with an indexed register (${nWith.toLocaleString("en-GB")} adverts, ${pct(nWith)}%) ·
        Grey: ${noReg.length} councils with no register yet (${nNo.toLocaleString("en-GB")}, ${pct(nNo)}%) ·
        Unfilled: council not placed from the advert's postcode or street (${nUnres.toLocaleString("en-GB")}, ${pct(nUnres)}%).
      </div>
    `;
  }

  function bindScrapeCoveragePopover(scrape, regs) {
    const wrap = document.getElementById("scrape-bar-wrap");
    const pop = document.getElementById("scrape-popover");
    if (!wrap || !pop || !scrape) return;
    const total = Number(scrape.total_listings || 0);
    const byName = {};
    (scrape.by_council || []).forEach((c) => { byName[c.council] = c; });
    const regByName = {};
    regs.forEach((r) => { regByName[r.council] = r; });
    const hidePop = () => pop.classList.add("hidden");
    let activeCouncil = null;
    const showScrape = (segEl) => {
      const c = segEl && byName[segEl.dataset.council];
      if (!c) { hidePop(); activeCouncil = null; return; }
      activeCouncil = c.council;
      const reg = regByName[c.council];
      const regAge = reg ? daysBetween(reg.snapshot_date) : null;
      const chip = reg
        ? `<span class="chip ${regAge != null && regAge > 180 ? "stale-red" : "fresh"}">Register ${regAge != null && regAge > 180 ? "stale" : "indexed"}</span>`
        : `<span class="chip partial">No register yet</span>`;
      pop.innerHTML = `
        <div class="coverage-pop-head"><strong>${esc(c.council)}</strong>${chip}</div>
        <div class="coverage-pop-meta">
          <span>${Number(c.n_listings).toLocaleString("en-GB")} OpenRent adverts scraped · ${((c.n_listings / Math.max(1, total)) * 100).toFixed(1)}% of all scraped</span>
          ${reg ? `<span>Register exported ${fmtDate(reg.snapshot_date)} (${regAge}d old)</span>` : ""}
        </div>
      `;
      placeBarPopover(wrap, pop, segEl);
    };
    const onHover = (e) => showScrape(e.target.closest && e.target.closest(".coverage-bar-seg"));
    wrap.addEventListener("mousemove", onHover);
    wrap.addEventListener("focusin", onHover);
    wrap.addEventListener("click", (e) => {
      const segEl = e.target.closest && e.target.closest(".coverage-bar-seg");
      if (!segEl) { hidePop(); activeCouncil = null; return; }
      if (!pop.classList.contains("hidden") && activeCouncil === segEl.dataset.council) {
        hidePop();
        activeCouncil = null;
      } else {
        showScrape(segEl);
      }
    });
    wrap.addEventListener("mouseleave", () => { hidePop(); activeCouncil = null; });
    wrap.addEventListener("focusout", (e) => { if (!wrap.contains(e.relatedTarget)) { hidePop(); activeCouncil = null; } });
    document.addEventListener("click", (e) => {
      if (!wrap.contains(e.target)) { hidePop(); activeCouncil = null; }
    });
  }

  function populateSelects() {
    const props = (state.data && state.data.properties) || [];
    const held = (state.data && state.data.held_back) || [];
    const catalog = (state.data && state.data.rule_catalog) || {};
    const inHeld = state.tier === "flagged";
    const pool = inHeld
      ? held
      : (state.tier === "ALL" ? props : props.filter((p) => p.verdict_tier === state.tier));

    const councilCounts = {};
    const ruleCounts = {};
    pool.forEach((item) => {
      if (item.council) councilCounts[item.council] = (councilCounts[item.council] || 0) + 1;
      if (inHeld) {
        (item.findings || []).forEach((k) => { ruleCounts[k] = (ruleCounts[k] || 0) + 1; });
      } else {
        const seen = new Set();
        (item.calibrated_flags || []).forEach((f) => {
          if (f.status !== "paused" && (f.p_joint || 0) > 0 && !seen.has(f.kind)) {
            seen.add(f.kind);
            ruleCounts[f.kind] = (ruleCounts[f.kind] || 0) + 1;
          }
        });
      }
    });

    const councils = Object.keys(councilCounts).sort();
    if (state.council !== "ALL" && !councilCounts[state.council]) councils.unshift(state.council);
    const cSel = document.getElementById("select-council");
    cSel.innerHTML = `<option value="ALL">All Councils (${pool.length.toLocaleString("en-GB")})</option>`;
    councils.forEach((c) => {
      const opt = document.createElement("option");
      opt.value = c;
      opt.textContent = `${c} (${(councilCounts[c] || 0).toLocaleString("en-GB")})`;
      cSel.appendChild(opt);
    });
    cSel.value = state.council;

    const rules = Object.keys(catalog).filter((k) => (ruleCounts[k] || 0) > 0 || state.rule === k);
    const rSel = document.getElementById("select-rule");
    rSel.innerHTML = `<option value="ALL">All Issues (${pool.length.toLocaleString("en-GB")})</option>`;
    rules.forEach((k) => {
      const opt = document.createElement("option");
      opt.value = k;
      opt.textContent = `${(catalog[k] && catalog[k].label) || k} (${(ruleCounts[k] || 0).toLocaleString("en-GB")})`;
      rSel.appendChild(opt);
    });
    rSel.value = state.rule;
  }

  function populateMethodSection() {
    const props = (state.data && state.data.properties) || [];
    const stats = (state.data && state.data.stats) || {};
    const cal = stats.calibration_summary || {};
    const shadow = stats.shadow_model_eval || {};
    const lp = stats.landlord_prior_summary || {};

    const counts = { likely_illegal: 0, high_priority: 0 };
    props.forEach((p) => { counts[p.verdict_tier] = (counts[p.verdict_tier] || 0) + 1; });

    const summaryEl = document.getElementById("method-summary");
    if (summaryEl) {
      summaryEl.innerHTML = `
        <div class="method-step-card">
          <strong>1. Read the advert</strong>
          We check whether the bedrooms, sharing clues, and local scheme mean a licence (or Band E+ EPC) is legally required.
        </div>
        <div class="method-step-card">
          <strong>2. Settle the street or door</strong>
          We check every building on the street first, then use Street View or a visible house number in the advert photos — never guessing a door from a map pin.
        </div>
        <div class="method-step-card">
          <strong>3. Check a current register</strong>
          Missing-licence checks only run on council registers under 180 days old; incomplete registers lower confidence, and doubt always favours the landlord.
        </div>`;
    }

    document.getElementById("method-tree").innerHTML = buildDecisionTreeHtml();
    document.getElementById("method-diagrams").innerHTML = buildMethodDiagramsHtml();

    const gcv = shadow.grouped_cv || {};
    const loco = shadow.leave_one_council_out || shadow.loco_cv || {};
    const base = shadow.heuristic_baseline || {};
    const fttVal = stats.ftt_validation || {};
    const metricsEl = document.getElementById("method-model-metrics");
    if (shadow.status === "trained_and_evaluated") {
      metricsEl.innerHTML = `
        <div><strong>Shadow HMO model: agreement with the rule-based verdicts (${shadow.n_labelled} adverts the rules decided, across ${shadow.n_unique_landlord_groups} landlord groups, each landlord kept to one fold):</strong></div>
        <div style="margin:4px 0 6px;">Its labels are the rules' own verdicts, not confirmed breaches, so these scores show how well it reproduces the rules, not how often it is right.</div>
        <div style="margin:4px 0 6px;">The Shadow HMO pattern never adds to other evidence and never triggers a public alert on its own unless standard rule checks could not settle the listing (unresolved house, stale/missing register, or missing household-size wording) and the model scores the advert at ${pct(shadow.operating_threshold)} or more. Where the usual checks already decide a property, it is shown only as a cue and not counted. The model reads only the advert's wording, price and terms; place names and postcodes are removed first.</div>
        <div class="model-bench-grid">
          <div class="sv-metric-pill"><span>Agreement PR-AUC (grouped)</span><strong>${gcv.pr_auc} (vs ${base.pr_auc} baseline)</strong></div>
          <div class="sv-metric-pill"><span>Agreement ROC-AUC (grouped)</span><strong>${gcv.roc_auc} (vs ${base.roc_auc} baseline)</strong></div>
          <div class="sv-metric-pill"><span>Agreement PR-AUC, unseen council</span><strong>${loco.pr_auc ?? "—"}</strong></div>
          <div class="sv-metric-pill"><span>Agreement in top 20 / 50</span><strong>${pct(gcv.precision_at_20)} / ${pct(gcv.precision_at_50)}</strong></div>
          <div class="sv-metric-pill"><span>Brier / ECE against rule verdicts (calibrated out of fold)</span><strong>${gcv.brier_score} / ${gcv.ece}</strong></div>
          <div class="sv-metric-pill"><span>Landlord prior (only lowers)</span><strong>mean factor ${lp.mean_bayes_factor ?? "—"} over ${lp.n_multi_property_evaluated || 0} homes</strong></div>
          ${fttVal.n_ftt_decisions ? `<div class="sv-metric-pill"><span>FTT RRO Streets (${fttVal.n_ftt_decisions} cases)</span><strong>${fttVal.matched_street_listings} matches (${fttVal.top_decile_enrichment ?? "—"}× lift)</strong></div>` : ""}
        </div>
      `;
    } else {
      metricsEl.innerHTML = `<div><strong>Statistical Model Validation:</strong> Evaluation summary will appear after pipeline run.</div>`;
    }

    document.getElementById("calibration-audit-box").innerHTML = `
      <div><strong>Active Audit (${fmtDate(cal.audit_date)}):</strong> ${counts.likely_illegal} Likely Illegal · ${counts.high_priority} High Priority (${props.length} alerts shown out of ${(stats.total_listings_audited || 0).toLocaleString("en-GB")} scraped listings; ${stats.excluded_low_or_refuted || 0} refuted, cleared, or low-confidence items excluded).</div>
    `;
  }

  function switchView(viewName) {
    if (viewName === "safeguards") viewName = "about";
    if (viewName === "landlords" && !isRepeatLandlordsEnabled()) viewName = "properties";
    state.view = viewName;
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      const on = btn.dataset.view === viewName;
      btn.classList.toggle("active", on);
      if (on) btn.setAttribute("aria-current", "page");
      else btn.removeAttribute("aria-current");
    });
    document.getElementById("view-properties").classList.toggle("hidden", viewName !== "properties");
    document.getElementById("view-landlords").classList.toggle("hidden", viewName !== "landlords");
    document.getElementById("view-councils").classList.toggle("hidden", viewName !== "councils");
    document.getElementById("view-about").classList.toggle("hidden", viewName !== "about");
    if (viewName === "about") renderAboutFunnel();
    document.getElementById("mobile-nav").classList.toggle("hidden", viewName !== "properties");
    if (viewName === "properties") {
      setTimeout(() => map.invalidateSize(), 60);
    }
  }

  function setMobileTab(tabName) {
    const ws = document.getElementById("view-properties");
    ws.setAttribute("data-mobile-tab", tabName);
    document.querySelectorAll(".mobile-tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.mobile === tabName));
    if (tabName === "map") {
      setTimeout(() => {
        map.invalidateSize();
        const pendingId = state.pendingMapFocus;
        state.pendingMapFocus = null;
        const p = pendingId && ((state.data && state.data.properties) || []).find((x) => x.listing_id === pendingId);
        if (p && mapIsVisible()) focusMapOn(p, false);
      }, 60);
    }
  }

  window.__selectProp = (id, fly) => selectProperty(id, fly, true);
  window.__copyText = (txt, okMsg) => copyText(txt, okMsg || "Copied to clipboard.");
  window.__toggleSave = (id) => {
    if (state.savedSet.has(id)) state.savedSet.delete(id);
    else state.savedSet.add(id);
    saveWatchlist();
    const p = (state.data.properties || []).find((x) => x.listing_id === id);
    if (p && state.selectedId === id) renderDossier(p);
    renderPropertiesView();
  };
  window.__copyShareLink = (id) => {
    const p = (state.data.properties || []).find((x) => x.listing_id === id);
    if (!p) return;
    updateUrlParams(p.listing_id, p.agent_name);
    copyText(window.location.href, "Share link copied to clipboard");
  };
  window.__openPrsExemptions = (_e, _url, fullPc) => {
    if (fullPc) {
      copyText(fullPc, `Copied postcode "${fullPc}" — paste into GOV.UK PRS Exemptions search`);
    }
  };
  window.__openRegisterLookup = (_e, _url, pc, council) => {
    if (pc) {
      copyText(pc, `Copied ${pc} — paste it into ${council || "the council"} HMO Register.`);
    }
  };
  window.__openLandlord = (name) => {
    if (!isRepeatLandlordsEnabled()) { window.__filterLandlord(name); return; }
    const input = document.getElementById("input-landlord-search");
    input.value = name;
    document.getElementById("chk-multi-council").checked = false;
    switchView("landlords");
    renderLandlordsView();
  };
  window.__filterLandlord = (name) => {
    state.search = name;
    setActiveTier("ALL");
    document.getElementById("input-search").value = name;
    switchView("properties");
    renderPropertiesView();
  };
  window.__filterCouncil = (council) => {
    state.council = council;
    document.getElementById("select-council").value = council;
    switchView("properties");
    renderPropertiesView();
  };
  window.__openLightbox = (src, caption, glow) => {
    const singleEl = document.getElementById("lightbox-single");
    const cmpEl = document.getElementById("lightbox-compare");
    const glowWrap = document.getElementById("lightbox-glow-wrap");
    if (singleEl) singleEl.classList.remove("hidden");
    if (cmpEl) { cmpEl.classList.add("hidden"); cmpEl.innerHTML = ""; }
    if (glowWrap) glowWrap.classList.add("hidden");
    document.getElementById("lightbox-title").textContent = "Street View Image Preview";
    document.getElementById("lightbox-img").src = src;
    const glowEl = document.getElementById("lightbox-glow");
    const glowOn = glow && !document.querySelector(".expand-body.sv-glow-off");
    glowEl.hidden = !glowOn;
    if (glowOn) glowEl.src = glow;
    else glowEl.removeAttribute("src");
    document.getElementById("lightbox-caption").textContent = caption;
    openModal("modal-lightbox");
  };
  window.__openCompareLightbox = (imgsJson, titleAddr) => {
    let imgs = [];
    try { imgs = JSON.parse(imgsJson || "[]"); } catch { imgs = []; }
    if (!imgs.length) return;
    const singleEl = document.getElementById("lightbox-single");
    const cmpEl = document.getElementById("lightbox-compare");
    const glowWrap = document.getElementById("lightbox-glow-wrap");
    const glowChk = document.getElementById("lightbox-glow-toggle");
    const hasGlow = imgs.some((im) => im.glow);
    const glowInitiallyOn = hasGlow && !document.querySelector(".expand-body.sv-glow-off");
    if (singleEl) singleEl.classList.add("hidden");
    if (cmpEl) {
      cmpEl.classList.remove("hidden");
      cmpEl.classList.toggle("cols-3", imgs.length >= 3);
      cmpEl.classList.toggle("sv-glow-off", !glowInitiallyOn);
      cmpEl.innerHTML = imgs.map((im) => `
        <div class="lightbox-compare-item">
          <div class="lightbox-compare-stack">
            <img src="${esc(im.src)}" alt="${esc(im.cap)}">
            ${im.glow ? `<img class="lightbox-glow" src="${esc(im.glow)}" alt="" aria-hidden="true">` : ""}
          </div>
          <div class="lightbox-compare-cap"><strong>${esc(im.cap)}</strong><br>${esc(im.detail || "")}</div>
        </div>
      `).join("");
    }
    if (glowWrap && glowChk) {
      glowWrap.classList.toggle("hidden", !hasGlow);
      glowChk.checked = glowInitiallyOn;
    }
    document.getElementById("lightbox-title").textContent = titleAddr ? `Side-by-Side Comparison — ${titleAddr}` : "Side-by-Side Street View Comparison";
    document.getElementById("lightbox-caption").textContent = "Compare the OpenRent exterior photo directly against Google Street View of the target house and neighbouring control.";
    openModal("modal-lightbox");
  };
  window.__switchRoleTab = (role, listingId) => {
    state.activeRoleTab = role;
    const p = ((state.data && state.data.properties) || []).find((x) => x.listing_id === listingId);
    if (p) renderDossier(p);
  };
  window.__closeTabletDossier = () => {
    const ws = document.getElementById("view-properties");
    if (ws) ws.classList.remove("tablet-dossier-open");
  };
  window.__copyCaseSummary = (id) => {
    const p = ((state.data && state.data.properties) || []).find((x) => x.listing_id === id);
    if (!p) return;
    const numId = String(p.listing_id || "").replace(/^openrent-/, "");
    const dispAddr = p.determined_address || p.address || "";
    const top = topFlag(p.calibrated_flags) || (p.calibrated_flags || [])[0] || {};
    const lines = [
      `Landlord Radar — Council Enforcement Case Brief`,
      `Property: ${dispAddr} (${p.council || ""})`,
      `Postcode: ${p.full_postcode || p.determined_postcode || p.postcode_outward || "N/A"}`,
      `OpenRent Advert: #${numId} (${openrentUrl(p)})`,
      `Advertised: ${p.bedrooms || "?"} beds · ${p.rent_pcm ? "£" + Math.round(p.rent_pcm) + "/mo" : "Rent N/A"} · Last seen ${fmtDate(p.advert_last_seen || p.detected_at)}`,
      `Primary Finding: ${top.label || "Housing compliance alert"} (${TIER_PLAIN_LABELS[p.verdict_tier] || p.verdict_label})`,
      `Address Basis: ${addressBasis(p).headline || addressBasis(p).label}`,
      `Register Snapshot Checked: ${p.register_snapshot_date ? fmtDate(p.register_snapshot_date) : "None"}`,
      p.evidence_sha256 ? `Evidence Archive SHA-256: ${p.evidence_sha256}` : null,
      `Public Record URL: ${window.location.href}`,
    ].filter(Boolean).join("\n");
    copyText(lines, "Officer case summary copied to clipboard.");
  };
  window.__openHeldBackFromSearch = (id) => {
    openHeldBack(id);
  };
  window.__jumpToCouncils = () => {
    switchView("councils");
  };
  window.__resetAllFilters = () => {
    const btn = document.getElementById("btn-reset-filters");
    if (btn) btn.click();
  };
  window.__openCorrectionModal = (id) => {
    const p = (state.data.properties || []).find((x) => x.listing_id === id);
    if (!p) return;
    const issueTitle = `Right of Reply / Licence Update — ${p.listing_id} (${p.council})`;
    const body = [
      "Hello Landlord Radar maintainers,",
      "",
      "I am the landlord, managing agent, or council officer for this listing and wish to provide a licence reference or correction:",
      `- Listing ID: ${p.listing_id}`,
      `- Advertised Street / Area: ${p.determined_address || p.address} (${p.council})`,
      `- Public Alias: ${p.agent_name}`,
      p.evidence_sha256 ? `- Evidence SHA-256: ${p.evidence_sha256}` : null,
      "",
      "Details / Licence Reference / Reason for Correction:",
      "[Please include council licence reference number, issue date, exemption reference, or clarify why an HMO licence is not required (e.g. single family / resident landlord + <=2 lodgers / pending duly made application ref).]",
    ].filter((line) => line !== null).join("\n");
    document.getElementById("report-title").textContent = "Report a Licence or Correction";
    const noteEl = document.getElementById("report-modal-note");
    if (noteEl) noteEl.textContent = "Send us a valid council licence number, exemption reference, or correction so we can verify and update this record.";
    const copyBtn = document.getElementById("btn-copy-report");
    copyBtn.textContent = "Copy Correction Text";
    copyBtn.dataset.mode = "correction";
    const emailBtn = document.getElementById("btn-email-report");
    emailBtn.textContent = "Submit via GitHub Issue ↗";
    emailBtn.setAttribute("target", "_blank");
    emailBtn.setAttribute("rel", "noopener");
    emailBtn.href = `https://github.com/Spiruel/landlord-radar/issues/new?title=${encodeURIComponent(issueTitle)}&body=${encodeURIComponent(body)}`;
    document.getElementById("report-textarea").value = body;
    openModal("modal-report");
  };

  // ---- Probability scatter: Right house (p_identity) against Rule breached (p_breach) ----
  // The two stay separate axes (CLAUDE.md invariant 1); the faint curves only mark where
  // their product, the ranking score, crosses 28% (High Priority) and 50% (Likely Illegal).
  const SCATTER_COLOURS = { likely_illegal: "#b91c1c", high_priority: "#d97706", flagged: "#64748b" };
  const scatter = { points: [], hover: null, box: null };

  // The strongest finding that still stands. A paused finding (no register, or one too
  // old to check against) keeps its two probabilities but counts for nothing, so plotting
  // it would put a held-back dot among the alerts.
  function topFlag(flags) {
    let best = null;
    (flags || []).forEach((f) => {
      if (f.p_identity == null || f.p_breach == null) return;
      if (f.status === "paused" || !(f.p_joint > 0)) return;
      // The model signal is about the advert, not a house, and can't make an alert by itself.
      if (f.kind === "shadow_hmo_indicator") return;
      if (!best || (f.p_joint || 0) > (best.p_joint || 0)) best = f;
    });
    return best;
  }

  function scatterPoints() {
    const pts = [];
    ((state.data && state.data.held_back) || []).forEach((h) => {
      const f = h.top || topFlag(h.calibrated_flags);  // the list row carries its top finding
      const cat = (state.data && state.data.rule_catalog) || {};
      if (f) pts.push({ x: f.p_identity, y: f.p_breach, cls: "flagged", id: h.listing_id, held: true, addr: h.address, label: f.label || (cat[f.kind] && cat[f.kind].label) || f.kind, council: h.council });
    });
    ((state.data && state.data.properties) || []).forEach((p) => {
      const f = topFlag(p.calibrated_flags);
      const cls = p.verdict_tier === "likely_illegal" ? "likely_illegal" : "high_priority";
      if (f) pts.push({ x: f.p_identity, y: f.p_breach, cls, id: p.listing_id, held: false, addr: p.determined_address || p.address, label: f.label || f.kind, council: p.council });
    });
    // Many findings share exact values (see the note on bands), so a dot is drawn once per
    // spot and class, sized by how many adverts sit there.
    const at = {};
    pts.forEach((pt) => { const k = `${pt.cls}|${pt.x.toFixed(3)}|${pt.y.toFixed(3)}`; (at[k] = at[k] || []).push(pt); });
    pts.forEach((pt) => { const g = at[`${pt.cls}|${pt.x.toFixed(3)}|${pt.y.toFixed(3)}`]; pt.n = g.length; pt.first = g[0] === pt; });
    // Grey first so the alerts are drawn on top.
    const order = { flagged: 0, high_priority: 1, likely_illegal: 2 };
    return pts.sort((a, b) => order[a.cls] - order[b.cls]);
  }

  function drawScatter() {
    const canvas = document.getElementById("scatter-canvas");
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const css = getComputedStyle(document.documentElement);
    const ink = css.getPropertyValue("--text-1").trim() || "#374151";
    const grid = css.getPropertyValue("--border").trim() || "#e5e7eb";
    const m = { l: 52, r: 14, t: 12, b: 42 };
    const pw = w - m.l - m.r, ph = h - m.t - m.b;
    scatter.box = { m, pw, ph };
    const X = (v) => m.l + v * pw, Y = (v) => m.t + (1 - v) * ph;
    ctx.font = "11px system-ui, sans-serif";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 10; i += 2) {
      const v = i / 10;
      ctx.strokeStyle = grid;
      ctx.beginPath(); ctx.moveTo(X(v), m.t); ctx.lineTo(X(v), m.t + ph); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(m.l, Y(v)); ctx.lineTo(m.l + pw, Y(v)); ctx.stroke();
      ctx.fillStyle = ink;
      ctx.textAlign = "center"; ctx.fillText(`${i * 10}%`, X(v), m.t + ph + 14);
      ctx.textAlign = "right"; ctx.fillText(`${i * 10}%`, m.l - 6, Y(v) + 4);
    }
    ctx.textAlign = "center";
    ctx.fillText("Likelihood of identifying the correct property", m.l + pw / 2, h - 6);
    ctx.save(); ctx.translate(13, m.t + ph / 2); ctx.rotate(-Math.PI / 2);
    ctx.fillText("Likelihood rule is breached (if correct property)", 0, 0); ctx.restore();
    // Where the product of the two crosses 28% and 50%.
    ctx.setLineDash([4, 4]);
    [0.28, 0.5].forEach((k) => {
      ctx.strokeStyle = ink; ctx.globalAlpha = 0.35;
      ctx.beginPath();
      for (let x = k; x <= 1.0001; x += 0.01) {
        const y = k / x;
        if (x === k) ctx.moveTo(X(x), Y(y)); else ctx.lineTo(X(x), Y(y));
      }
      ctx.stroke();
      ctx.globalAlpha = 0.7; ctx.fillStyle = ink; ctx.textAlign = "left";
      ctx.fillText(`combined: ${Math.round(k * 100)}%`, X(1) - 82, Y(k) - 4);
    });
    ctx.setLineDash([]); ctx.globalAlpha = 1;
    scatter.points.forEach((pt) => {
      pt.px = X(pt.x); pt.py = Y(pt.y);
      if (!pt.first) return;  // drawn once per spot
      const r = (pt.cls === "flagged" ? 3 : 4.5) * Math.min(3, Math.sqrt(pt.n || 1));
      ctx.beginPath(); ctx.arc(pt.px, pt.py, r, 0, Math.PI * 2);
      ctx.fillStyle = SCATTER_COLOURS[pt.cls];
      ctx.globalAlpha = pt.cls === "flagged" ? 0.45 : 0.9;
      ctx.fill();
      if (pt.cls !== "flagged") { ctx.globalAlpha = 1; ctx.strokeStyle = "#fff"; ctx.stroke(); }
    });
    ctx.globalAlpha = 1;
    if (scatter.hover) {
      ctx.beginPath(); ctx.arc(scatter.hover.px, scatter.hover.py, 7, 0, Math.PI * 2);
      ctx.strokeStyle = ink; ctx.lineWidth = 2; ctx.stroke();
    }
  }

  function nearestScatterPoint(e) {
    const rect = e.currentTarget.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    let best = null, bestD = 81; // within 9px
    // Alerts last in the array: prefer them on ties by scanning backwards.
    for (let i = scatter.points.length - 1; i >= 0; i--) {
      const pt = scatter.points[i];
      const d = (pt.px - mx) ** 2 + (pt.py - my) ** 2;
      if (d < bestD) { bestD = d; best = pt; }
    }
    return { pt: best, mx, my };
  }

  function openScatterModal() {
    scatter.points = scatterPoints();
    const counts = { likely_illegal: 0, high_priority: 0, flagged: 0 };
    scatter.points.forEach((pt) => { counts[pt.cls] += 1; });
    const nHeld = ((state.data && state.data.held_back) || []).length;
    const scanned = state.data && state.data.stats && state.data.stats.total_listings_audited;
    const excludedCount = nHeld > counts.flagged ? (nHeld - counts.flagged).toLocaleString("en-GB") : null;
    const scannedText = scanned ? `${Number(scanned).toLocaleString("en-GB")} ` : "";
    document.getElementById("scatter-note").innerHTML = `
      <div>Each dot is a flagged advert, plotted by how likely we are to have identified the right property (across) against how likely a rule is breached if it is that property (up). Hover for details or click any dot to open it.</div>
      <details class="method-breakdown">
        <summary>How to read this chart &amp; why dots form horizontal bands</summary>
        <div class="method-breakdown-body">
          <ul class="report-bullets">
            <li><strong>What is excluded:</strong> Clean adverts among the ${esc(scannedText)}adverts scanned have no breach probabilities and are omitted${excludedCount ? `, along with ${esc(excludedCount)} flagged adverts whose rule checks are paused, struck out, or model-only` : ""}.</li>
            <li><strong>Dot size &amp; ranking:</strong> Larger dots represent multiple adverts sharing the exact same coordinates. Within a band, alerts are ranked by the combined product of both axes.</li>
            <li><strong>Why horizontal bands appear:</strong> Rule-breach scores start from discrete evidence tiers (e.g. room lets vs. whole-house sharing clues), scaled by council certainty and register completeness. Those starting weights are hand-set and tracked against verification outcomes on the About page.</li>
          </ul>
        </div>
      </details>
    `;
    document.getElementById("scatter-legend").innerHTML = [
      ["likely_illegal", "Likely Illegal"], ["high_priority", "High Priority"], ["flagged", "Flagged (not an alert)"],
    ].map(([k, l]) => `<span><i style="background:${SCATTER_COLOURS[k]}"></i>${l} (${counts[k].toLocaleString("en-GB")})</span>`).join("");

    const canvasEl = document.getElementById("scatter-canvas");
    if (canvasEl) {
      canvasEl.setAttribute(
        "aria-label",
        `Scatter plot of ${scatter.points.length} flagged adverts: ${counts.likely_illegal} Likely Illegal, ${counts.high_priority} High Priority, ${counts.flagged} Flagged.`
      );
    }

    const tierNames = { likely_illegal: "Likely Illegal", high_priority: "High Priority", flagged: "Flagged" };
    const summaryRows = ["likely_illegal", "high_priority", "flagged"].map((cls) => {
      const sub = scatter.points.filter((pt) => pt.cls === cls);
      if (!sub.length) return "";
      const xs = sub.map((pt) => pt.x);
      const ys = sub.map((pt) => pt.y);
      const xRange = Math.min(...xs) === Math.max(...xs) ? pct(xs[0]) : `${pct(Math.min(...xs))}–${pct(Math.max(...xs))}`;
      const yRange = Math.min(...ys) === Math.max(...ys) ? pct(ys[0]) : `${pct(Math.min(...ys))}–${pct(Math.max(...ys))}`;
      return `<tr><td>${esc(tierNames[cls])}</td><td>${sub.length.toLocaleString("en-GB")}</td><td>${xRange}</td><td>${yRange}</td></tr>`;
    }).filter(Boolean).join("");
    const topClusters = scatter.points
      .filter((pt) => pt.first)
      .slice()
      .sort((a, b) => (b.n || 1) - (a.n || 1))
      .slice(0, 8)
      .map((pt) => `<tr><td>${esc(tierNames[pt.cls])}</td><td>${pct(pt.x)}</td><td>${pct(pt.y)}</td><td>${(pt.n || 1).toLocaleString("en-GB")}</td></tr>`)
      .join("");
    const scatterTableEl = document.getElementById("scatter-table");
    if (scatterTableEl) {
      scatterTableEl.innerHTML = `
        <table class="method-table">
          <thead><tr><th>Tier</th><th>Adverts</th><th>Property match range</th><th>Rule-breach range</th></tr></thead>
          <tbody>${summaryRows}</tbody>
        </table>
        ${topClusters ? `
          <div style="margin-top:8px;"><strong>Largest stacked coordinates (top 8):</strong></div>
          <table class="method-table">
            <thead><tr><th>Tier</th><th>Property match</th><th>Rule-breach</th><th>Adverts</th></tr></thead>
            <tbody>${topClusters}</tbody>
          </table>
        ` : ""}
      `;
    }

    scatter.hover = null;
    document.getElementById("scatter-tip").classList.add("hidden");
    openModal("modal-scatter");
    drawScatter();
  }

  function openHeldBack(id) {
    const h = ((state.data && state.data.held_back) || []).find((x) => x.listing_id === id);
    if (!h) return;
    setActiveTier("flagged");
    switchView("properties");
    renderPropertiesView();
    const [reasonLabel, reasonText] = HELD_BACK_REASONS[h.reason] || ["Held back", ""];
    showHeldBack(h, reasonLabel, reasonText);
    const card = document.querySelector(`.prop-card.held-back[data-id="${CSS.escape(id)}"]`);
    if (card) { card.classList.add("selected"); card.scrollIntoView({ block: "nearest" }); }
    const marker = markerById[id];
    if (marker && mapIsVisible()) {
      map.setView(marker.getLatLng(), Math.max(map.getZoom(), 16));
      marker.openPopup();
    }
    if (window.innerWidth <= 860) setMobileTab("dossier");
  }

  (function bindScatter() {
    const canvas = document.getElementById("scatter-canvas");
    const tip = document.getElementById("scatter-tip");
    canvas.addEventListener("mousemove", (e) => {
      const { pt, mx, my } = nearestScatterPoint(e);
      if (pt !== scatter.hover) { scatter.hover = pt; drawScatter(); }
      canvas.style.cursor = pt ? "pointer" : "crosshair";
      if (!pt) { tip.classList.add("hidden"); return; }
      const tierText = { likely_illegal: "Likely Illegal", high_priority: "High Priority", flagged: "Flagged, not an alert" }[pt.cls];
      tip.innerHTML = `<strong>${esc(pt.addr)}</strong><br>${esc(pt.council || "")} · ${esc(tierText)}<br>${esc(pt.label)}: correct property likelihood ${pct(pt.x)}, rule-breach likelihood ${pct(pt.y)}${pt.n > 1 ? `<br><em>${pt.n - 1} other advert${pt.n > 2 ? "s" : ""} at exactly this spot</em>` : ""}`;
      tip.classList.remove("hidden");
      const left = Math.min(mx + 12, canvas.clientWidth - tip.offsetWidth - 4);
      const top = my > canvas.clientHeight / 2 ? my - tip.offsetHeight - 10 : my + 12;
      tip.style.left = `${Math.max(4, left)}px`;
      tip.style.top = `${top}px`;
    });
    canvas.addEventListener("mouseleave", () => { scatter.hover = null; tip.classList.add("hidden"); drawScatter(); });
    canvas.addEventListener("click", (e) => {
      const { pt } = nearestScatterPoint(e);
      if (!pt) return;
      closeModal("modal-scatter");
      if (pt.held) { openHeldBack(pt.id); return; }
      if (state.tier === "flagged") {
        setActiveTier("ALL");
      }
      switchView("properties");
      selectProperty(pt.id, true, true);
    });
    window.addEventListener("resize", () => {
      if (document.getElementById("modal-scatter").classList.contains("open")) drawScatter();
    });
    document.getElementById("btn-scanned").addEventListener("click", openScatterModal);
  })();

  // ---- Register viewer: our whole copy of one council's register, loaded on demand ----
  const REGISTER_PAGE = 100;
  const REGISTER_LABELS = {
    licence_ref: "Ref", address: "Address", postcode: "Postcode", scheme: "Scheme", max_persons: "Max people",
    max_households: "Max households", issued: "Issued", expires: "Expires", status: "Status", holder: "Holder",
  };
  const registerView = { reg: null, index: null, district: null, table: null, shown: [], keep: [], page: 0, haystack: [] };

  // Registers and adverts spell the same street differently ("South Bank Road",
  // "Southbank Rd"), so search compares words with abbreviations expanded, and spacing
  // and punctuation removed.
  const STREET_ABBR = { rd: "road", st: "street", ave: "avenue", av: "avenue", ln: "lane", cl: "close", dr: "drive",
    cres: "crescent", gdns: "gardens", gro: "grove", pl: "place", sq: "square", ter: "terrace", terr: "terrace", ct: "court" };
  function registerCompact(text) {
    return String(text).toLowerCase().replace(/[^a-z0-9\s]/g, " ").split(/\s+/).filter(Boolean)
      .map((w) => STREET_ABBR[w] || w).join("");
  }

  function renderRegisterRows() {
    const q = document.getElementById("register-search").value.trim().toLowerCase();
    const scheme = document.getElementById("register-scheme").value;
    const t = registerView.table;
    const iScheme = t.columns.indexOf("scheme");
    const terms = q.split(/\s+/).filter(Boolean);
    const compactQ = registerCompact(q);
    registerView.shown = [];
    t.rows.forEach((row, i) => {
      if (scheme && row[iScheme] !== scheme) return;
      const hay = registerView.haystack[i];
      if (terms.every((term) => hay.text.includes(term)) || (compactQ && hay.compact.includes(compactQ))) registerView.shown.push(row);
    });
    const n = registerView.shown.length;
    const pages = Math.max(1, Math.ceil(n / REGISTER_PAGE));
    registerView.page = Math.min(registerView.page, pages - 1);
    const start = registerView.page * REGISTER_PAGE;
    const slice = registerView.shown.slice(start, start + REGISTER_PAGE);
    const keep = registerView.keep;
    const dateCols = new Set([t.columns.indexOf("issued"), t.columns.indexOf("expires")]);
    const noMatchMsg = q
      ? `No licences match “${esc(q)}” in ${esc(registerView.district === "other" ? "entries with no postcode" : registerView.district)}. Try switching postcode district above or clearing the search.`
      : "No licences match.";
    document.getElementById("register-body").innerHTML = slice.map((row) => `<tr>${keep.map((ci) => {
      const v = row[ci];
      return `<td>${v == null || v === "" ? "" : esc(dateCols.has(ci) ? fmtDate(v) : String(v))}</td>`;
    }).join("")}</tr>`).join("") || `<tr><td colspan="${keep.length}">${noMatchMsg}</td></tr>`;
    document.getElementById("register-count").textContent =
      `${n.toLocaleString("en-GB")} of ${t.rows.length.toLocaleString("en-GB")} licences in ${registerView.district === "other" ? "entries with no postcode" : registerView.district}${n ? ` · showing ${(start + 1).toLocaleString("en-GB")}–${(start + slice.length).toLocaleString("en-GB")}` : ""}`;
    document.getElementById("register-page").textContent = `Page ${registerView.page + 1} of ${pages.toLocaleString("en-GB")}`;
    document.getElementById("register-prev").disabled = registerView.page === 0;
    document.getElementById("register-next").disabled = registerView.page >= pages - 1;
  }

  // The register is published a postcode district at a time (api.js): the viewer opens
  // on the property's district, or the council's largest, and searches within it.
  window.__openRegister = (council, query, district) => {
    const reg = ((state.data && state.data.registers) || []).find((r) => r.council === council);
    if (!reg || !reg.table_path) return;
    const modal = document.getElementById("modal-register");
    document.getElementById("register-title").textContent = `Our copy of the ${council} register`;
    const safeRegSrc = safeHttpUrl(reg.source_url);
    const safeRegUrl = safeHttpUrl(reg.register_url);
    const links = [
      safeRegSrc ? `<a href="${esc(safeRegSrc)}" target="_blank" rel="noopener">Source: ${esc(registerSourceLabel(safeRegSrc))} ↗</a>` : "",
      safeRegUrl ? `<a href="${esc(safeRegUrl)}" target="_blank" rel="noopener">Live register ↗</a>` : "",
    ].filter(Boolean).join(" · ");
    document.getElementById("register-note").innerHTML =
      `Copy dated ${esc(fmtDate(reg.snapshot_date))}, shown one postcode district at a time. Licence holders are shown under pseudonyms. A licence granted since then won't be here: check the live register.${links ? ` ${links}` : ""}`;
    document.getElementById("register-search").value = query || "";
    document.getElementById("register-district").innerHTML = "";
    document.getElementById("register-body").innerHTML = `<tr><td>Loading…</td></tr>`;
    document.getElementById("register-head").innerHTML = "";
    document.getElementById("register-count").textContent = "";
    openModal("modal-register");
    registerView.reg = reg;
    window.LRApi.registerIndex(reg)
      .then((idx) => {
        if (registerView.reg !== reg) return;
        registerView.index = idx;
        const ds = idx.districts || [];
        const want = String(district || "").toUpperCase();
        const pick = (ds.find((d) => d.district === want) || ds.slice().sort((a, b) => b.n - a.n)[0] || {}).district;
        document.getElementById("register-district").innerHTML = ds.map((d) =>
          `<option value="${esc(d.district)}"${d.district === pick ? " selected" : ""}>${esc(d.district === "other" ? "No postcode" : d.district)} (${d.n.toLocaleString("en-GB")})</option>`).join("");
        if (pick) loadRegisterDistrict(pick);
        else document.getElementById("register-body").innerHTML = `<tr><td>No licences in our copy.</td></tr>`;
      })
      .catch(() => { document.getElementById("register-body").innerHTML = `<tr><td>Couldn't load this register.</td></tr>`; });
  };

  function loadRegisterDistrict(district) {
    const reg = registerView.reg, idx = registerView.index;
    const seq = (registerView.reqSeq = (registerView.reqSeq || 0) + 1);
    document.getElementById("register-body").innerHTML = `<tr><td>Loading…</td></tr>`;
    window.LRApi.registerDistrict(reg, district)
      .then((shard) => {
        if (registerView.reg !== reg || registerView.reqSeq !== seq) return;
        const t = { columns: idx.columns, rows: shard.rows || [] };
        registerView.table = t;
        registerView.district = district;
        registerView.page = 0;
        // Hide columns this council's register leaves empty.
        registerView.keep = t.columns.map((_, ci) => ci).filter((ci) => t.rows.some((r) => r[ci] != null && r[ci] !== ""));
        registerView.haystack = t.rows.map((r) => {
          const text = r.filter((v) => v != null).join(" ").toLowerCase();
          return { text, compact: registerCompact(text) };
        });
        document.getElementById("register-head").innerHTML =
          `<tr>${registerView.keep.map((ci) => `<th>${esc(REGISTER_LABELS[t.columns[ci]] || t.columns[ci])}</th>`).join("")}</tr>`;
        const iScheme = t.columns.indexOf("scheme");
        const schemes = [...new Set(t.rows.map((r) => r[iScheme]).filter(Boolean))].sort();
        document.getElementById("register-scheme").innerHTML =
          `<option value="">All schemes</option>${schemes.map((x) => `<option value="${esc(x)}">${esc(x)}</option>`).join("")}`;
        renderRegisterRows();
      })
      .catch(() => { document.getElementById("register-body").innerHTML = `<tr><td>Couldn't load this district.</td></tr>`; });
  }

  (function bindRegisterViewer() {
    let timer = null;
    document.getElementById("register-search").addEventListener("input", () => {
      clearTimeout(timer);
      timer = setTimeout(() => { registerView.page = 0; if (registerView.table) renderRegisterRows(); }, 120);
    });
    document.getElementById("register-district").addEventListener("change", (e) => loadRegisterDistrict(e.target.value));
    document.getElementById("register-scheme").addEventListener("change", () => { registerView.page = 0; if (registerView.table) renderRegisterRows(); });
    document.getElementById("register-prev").addEventListener("click", () => { registerView.page -= 1; renderRegisterRows(); document.querySelector(".register-table-wrap").scrollTop = 0; });
    document.getElementById("register-next").addEventListener("click", () => { registerView.page += 1; renderRegisterRows(); document.querySelector(".register-table-wrap").scrollTop = 0; });
  })();

  // Close buttons and backdrop clicks for the two modals above.
  ["modal-scatter", "modal-register"].forEach((id) => {
    const el = document.getElementById(id);
    el.addEventListener("click", (e) => { if (e.target === el || e.target.closest("[data-close-modal]")) closeModal(id); });
  });

  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });
  document.querySelectorAll(".mobile-tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => setMobileTab(btn.dataset.mobile));
  });
  document.querySelectorAll(".tier-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      setActiveTier(pill.dataset.tier);
      updateUrlParams(state.selectedId, state.selectedAgent);
      renderPropertiesView();
    });
  });

  let searchDebounceTimer = null;
  document.getElementById("input-search").addEventListener("input", (e) => {
    state.search = e.target.value;
    clearTimeout(searchDebounceTimer);
    searchDebounceTimer = setTimeout(() => {
      updateUrlParams(state.selectedId, state.selectedAgent);
      renderPropertiesView();
    }, 150);
  });
  document.getElementById("select-council").addEventListener("change", (e) => { state.council = e.target.value; updateUrlParams(state.selectedId, state.selectedAgent); renderPropertiesView(); });
  document.getElementById("select-rule").addEventListener("change", (e) => { state.rule = e.target.value; updateUrlParams(state.selectedId, state.selectedAgent); renderPropertiesView(); });
  document.getElementById("select-sort").addEventListener("change", (e) => { state.sortBy = e.target.value; updateUrlParams(state.selectedId, state.selectedAgent); renderPropertiesView(); });
  document.getElementById("chk-sv-only").addEventListener("change", (e) => { state.svOnly = e.target.checked; updateUrlParams(state.selectedId, state.selectedAgent); renderPropertiesView(); });
  document.getElementById("chk-sv-checked").addEventListener("change", (e) => { state.svCheckedOnly = e.target.checked; updateUrlParams(state.selectedId, state.selectedAgent); renderPropertiesView(); });
  document.getElementById("chk-saved-only").addEventListener("change", (e) => { state.savedOnly = e.target.checked; renderPropertiesView(); });

  const councilSearchEl = document.getElementById("input-council-search");
  if (councilSearchEl) {
    councilSearchEl.addEventListener("input", (e) => { state.councilSearch = e.target.value; renderRegistersList(); });
  }
  const councilSortEl = document.getElementById("select-council-sort");
  if (councilSortEl) {
    councilSortEl.addEventListener("change", (e) => { state.councilSort = e.target.value; renderRegistersList(); });
  }

  const toggleListBtn = document.getElementById("btn-toggle-list");
  if (toggleListBtn) {
    toggleListBtn.addEventListener("click", () => {
      const ws = document.getElementById("view-properties");
      const collapsed = ws.classList.toggle("list-collapsed");
      toggleListBtn.setAttribute("aria-pressed", collapsed ? "true" : "false");
      toggleListBtn.textContent = collapsed ? "Show list ›" : "‹ Hide list";
      setTimeout(() => map.invalidateSize(), 60);
    });
  }
  const tabletBackdrop = document.getElementById("tablet-dossier-backdrop");
  if (tabletBackdrop) tabletBackdrop.addEventListener("click", window.__closeTabletDossier);

  const helpMenuBtn = document.getElementById("btn-help-menu");
  const navActionsMenu = document.getElementById("nav-actions-menu");
  if (helpMenuBtn && navActionsMenu) {
    helpMenuBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      const open = navActionsMenu.classList.toggle("open");
      helpMenuBtn.setAttribute("aria-expanded", open ? "true" : "false");
    });
    navActionsMenu.addEventListener("click", () => {
      navActionsMenu.classList.remove("open");
      helpMenuBtn.setAttribute("aria-expanded", "false");
    });
    document.addEventListener("click", (e) => {
      if (!navActionsMenu.contains(e.target) && e.target !== helpMenuBtn) {
        navActionsMenu.classList.remove("open");
        helpMenuBtn.setAttribute("aria-expanded", "false");
      }
    });
  }

  const toggleFiltersBtn = document.getElementById("btn-toggle-filters");
  const filtersBoxEl = document.getElementById("filters-box");
  if (toggleFiltersBtn && filtersBoxEl) {
    toggleFiltersBtn.addEventListener("click", () => {
      const open = filtersBoxEl.classList.toggle("filters-open");
      toggleFiltersBtn.setAttribute("aria-expanded", open ? "true" : "false");
    });
  }

  const lightboxGlowToggle = document.getElementById("lightbox-glow-toggle");
  if (lightboxGlowToggle) {
    lightboxGlowToggle.addEventListener("change", (e) => {
      const cmpEl = document.getElementById("lightbox-compare");
      if (cmpEl) cmpEl.classList.toggle("sv-glow-off", !e.target.checked);
    });
  }

  document.getElementById("btn-reset-filters").addEventListener("click", () => {
    state.search = "";
    state.council = "ALL";
    state.rule = "ALL";
    state.sortBy = "illegal_first";
    state.svOnly = false;
    state.svCheckedOnly = false;
    state.savedOnly = false;
    setActiveTier("ALL");
    document.getElementById("input-search").value = "";
    document.getElementById("select-council").value = "ALL";
    document.getElementById("select-rule").value = "ALL";
    document.getElementById("select-sort").value = "illegal_first";
    document.getElementById("chk-sv-only").checked = false;
    document.getElementById("chk-sv-checked").checked = false;
    document.getElementById("chk-saved-only").checked = false;
    updateUrlParams(state.selectedId, state.selectedAgent);
    renderPropertiesView();
  });

  document.getElementById("input-landlord-search").addEventListener("input", renderLandlordsView);
  document.getElementById("chk-multi-council").addEventListener("change", renderLandlordsView);

  document.getElementById("btn-open-method").addEventListener("click", () => openModal("modal-method"));
  document.getElementById("btn-close-method").addEventListener("click", () => closeModal("modal-method"));
  document.getElementById("btn-close-report").addEventListener("click", () => closeModal("modal-report"));
  document.getElementById("modal-report").addEventListener("click", (e) => {
    if (e.target === e.currentTarget) closeModal("modal-report");
  });
  document.getElementById("btn-close-lightbox").addEventListener("click", () => closeModal("modal-lightbox"));
  document.getElementById("modal-lightbox").addEventListener("click", (e) => {
    if (e.target === e.currentTarget) closeModal("modal-lightbox");
  });
  document.getElementById("modal-method").addEventListener("click", (e) => {
    if (e.target === e.currentTarget) closeModal("modal-method");
  });
  document.getElementById("btn-copy-report").addEventListener("click", () => {
    const txt = document.getElementById("report-textarea").value;
    copyText(txt, "Correction text copied to clipboard.");
  });
  document.getElementById("btn-dismiss-banner").addEventListener("click", () => document.getElementById("deep-link-banner").classList.add("hidden"));

  // Load the public data (api.js), filter strictly to High Priority / Likely Illegal, and bootstrap
  window.LRApi.site()
    .then((data) => {
      const rawProps = data.properties || [];
      const activeProps = rawProps.filter((p) => isPublicAlertProperty(p));
      data.properties = activeProps;
      state.data = data;

      state.portfolioCounts = {};
      activeProps.forEach((p) => {
        if (p.agent_name && p.agent_name !== "Unattributed Agent") {
          state.portfolioCounts[p.agent_name] = (state.portfolioCounts[p.agent_name] || 0) + 1;
        }
      });

      renderFreshnessPill();
      renderTierCounts();
      populateSelects();
      populateMethodSection();
      applyFeatureFlags();
      renderLandlordsView();
      renderCouncilsView();
      renderAboutFunnel();

      const params = new URLSearchParams(window.location.search);
      const qListing = params.get("listing");
      const qLandlord = params.get("landlord");
      const qTier = params.get("tier");
      const qCouncil = params.get("council");
      const qRule = params.get("rule");
      const qSort = params.get("sort");
      const qSv = params.get("sv");
      const qSvChecked = params.get("svChecked");
      const qSearch = params.get("q");

      if (qTier && ["ALL", "likely_illegal", "high_priority", "flagged"].includes(qTier)) {
        setActiveTier(qTier);
      }
      if (qCouncil) {
        state.council = qCouncil;
        const cSel = document.getElementById("select-council");
        if (cSel && Array.from(cSel.options).some((o) => o.value === qCouncil)) cSel.value = qCouncil;
      }
      if (qRule) {
        state.rule = qRule;
        const rSel = document.getElementById("select-rule");
        if (rSel && Array.from(rSel.options).some((o) => o.value === qRule)) rSel.value = qRule;
      }
      if (qSort) {
        state.sortBy = qSort;
        const sSel = document.getElementById("select-sort");
        if (sSel && Array.from(sSel.options).some((o) => o.value === qSort)) sSel.value = qSort;
      }
      if (qSv === "1") {
        state.svOnly = true;
        document.getElementById("chk-sv-only").checked = true;
      }
      if (qSvChecked === "1") {
        state.svCheckedOnly = true;
        document.getElementById("chk-sv-checked").checked = true;
      }
      if (qSearch) {
        state.search = qSearch;
        document.getElementById("input-search").value = qSearch;
      }

      let matched = null;
      if (qListing) {
        matched = activeProps.find((p) => p.listing_id === qListing);
        if (!matched) {
          const banner = document.getElementById("deep-link-banner");
          document.getElementById("deep-link-banner-text").textContent =
            `Listing ${qListing} is not in the active High Priority / Likely Illegal feed (cleared, refuted, or low-confidence listings are removed). Showing active Likely Illegal alerts first.`;
          banner.classList.remove("hidden");
        }
      }

      if (!matched && qLandlord) {
        const byLandlord = activeProps.find((p) => p.agent_name === qLandlord);
        if (byLandlord) {
          state.search = qLandlord;
          document.getElementById("input-search").value = qLandlord;
          matched = byLandlord;
        }
      }

      if (!matched && activeProps.length > 0) {
        matched = activeProps.find((p) => isSvConfirmed(p)) || activeProps[0];
      }

      if (matched) {
        state.selectedId = matched.listing_id;
        state.selectedAgent = matched.agent_name !== "Unattributed Agent" ? matched.agent_name : null;
        renderDossier(matched);
      }
      renderPropertiesView();

      if (!hasTutorialDismissed()) {
        openTutorial();
      }
    })
    .catch((err) => {
      document.getElementById("property-list").innerHTML = `<div class="loading-state">Failed to load audit data (${esc(err.message)}).</div>`;
    });
})();
